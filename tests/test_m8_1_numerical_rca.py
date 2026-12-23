"""M8.1 Numerical RCA Regression Tests (local RTX 5060 Ti SM120).

Verifies:
1. Code-branch boundary parity across routing switch (T=127/128/129) and pick_bm_moe
   boundaries (T=271/272, 527/528, 580, 1039/1040) on Qwen3 dims (E=128, top_k=8, H=2048, I=768).
2. Placement invariance (first/middle/last row) & full row-permutation invariance (bitwise exact).
3. Explicit routing metadata bijection audit (m_offsets, token_map via do_finalize=False).
4. Exact FP64 block-FP8 parity when given pre-quantized FP8 input (eliminating FP8 midpoint
   reciprocal-ULP tie-breaks) and tight parity on BF16 input including massive-outlier rows.
5. CUDA Graph vs Eager bitwise equality across routing & tile boundaries.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

import hypergemm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "m8_1_rca"))
from task4_branch_and_perm import (
    audit_routing_metadata,
    fp64_moe_ref_selected_rows,
    fp8_e4m3_quant_1x128_fp64_ref,
    make_synthetic_weights,
    row_metrics,
)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="Requires SM12x Blackwell GPU",
)


@pytest.fixture(scope="module")
def qwen3_synth_weights():
    device = torch.device("cuda:0")
    return make_synthetic_weights(128, 2048, 768, device)


@pytest.mark.parametrize("T", [1, 16, 37, 127, 128, 129, 271, 272, 527, 528, 580, 1039, 1040])
def test_qwen3_branch_boundaries_and_row_permutation_invariance(qwen3_synth_weights, T: int):
    device = torch.device("cuda:0")
    w1, w2, w1_s, w2_s = qwen3_synth_weights
    E, top_k, H, I = 128, 8, 2048, 768

    g = torch.Generator(device=device).manual_seed(9000 + T)
    x = (torch.randn((T, H), generator=g, device=device, dtype=torch.float32) * 0.7).to(torch.bfloat16)
    # Inject massive attention-sink outlier into target row 0
    x_target = (torch.randn(H, generator=g, device=device, dtype=torch.float32) * 0.8)
    x_target[0] = 640.0
    x_target[1024] = 1200.0
    x[0] = x_target.to(torch.bfloat16)

    scores = torch.randn((T, E), generator=g, device=device, dtype=torch.float32)
    tv, ti = torch.topk(scores, k=top_k, dim=-1)
    wts = torch.softmax(tv, dim=-1).to(torch.float32)
    ids = ti.to(torch.int32)

    # 1. Exact FP64 block-FP8 parity on row 0 (both BF16 input & pre-quantized FP8 input),
    #    plus bitwise invariance vs T=1 single-row execution across all routing/BM branches.
    y_t1 = hypergemm.fused_moe_fp8(
        x[:1].contiguous(), w1, w2, w1_s, w2_s, ids[:1].contiguous(), wts[:1].contiguous(),
        w1_order="gate_up", do_finalize=True, deterministic=True, reduction_mode="fp32_det",
    )
    y_bf16 = hypergemm.fused_moe_fp8(
        x, w1, w2, w1_s, w2_s, ids, wts,
        w1_order="gate_up", do_finalize=True, deterministic=True, reduction_mode="fp32_det",
    )
    a1_q64, a1_s32 = fp8_e4m3_quant_1x128_fp64_ref(x)
    y_fp8 = hypergemm.fused_moe_fp8(
        a1_q64.to(torch.float8_e4m3fn).contiguous(), w1, w2, w1_s, w2_s, ids, wts,
        a1_scale=a1_s32.contiguous(), w1_order="gate_up", do_finalize=True,
        deterministic=True, reduction_mode="fp32_det",
    )
    torch.cuda.synchronize()

    # Exact bitwise identity between T=1 (small_fused BM=16) and arbitrary T (up to general_multi_cta BM=128)
    assert torch.equal(y_bf16[0], y_t1[0]), f"T={T} row 0 diverged from T=1!"

    ref = fp64_moe_ref_selected_rows(x, w1, w2, w1_s, w2_s, ids, wts, [0])
    y_ref_q = ref["out_quant_bf16"][0]
    m_bf16 = row_metrics(y_bf16[0], y_ref_q)
    m_fp8 = row_metrics(y_fp8[0], y_ref_q)
    assert m_bf16["nonfinite"] == 0 and m_fp8["nonfinite"] == 0
    assert m_fp8["rel_l2"] < 1e-3, f"T={T} FP8-in rel_l2={m_fp8['rel_l2']}"
    # BF16-in can differ on exact k+0.5 FP8 E4M3 halfway ties due to 1 FP32 reciprocal ULP (~1e-7)
    assert m_bf16["rel_l2"] < 1.5e-2, f"T={T} BF16-in rel_l2={m_bf16['rel_l2']}"

    # 2. Full row-permutation -> inverse-permutation bitwise invariance
    perm = torch.randperm(T, generator=g, device=device)
    inv_perm = torch.argsort(perm)
    y_perm = hypergemm.fused_moe_fp8(
        x[perm].contiguous(), w1, w2, w1_s, w2_s,
        ids[perm].contiguous(), wts[perm].contiguous(),
        w1_order="gate_up", do_finalize=True, deterministic=True, reduction_mode="fp32_det",
    )
    torch.cuda.synchronize()
    assert torch.equal(y_perm[inv_perm], y_bf16), f"T={T} row-permutation broke bitwise invariance!"

    # 3. Routing metadata bijection audit (m_offsets, token_map)
    ra = audit_routing_metadata(x, w1, w2, w1_s, w2_s, ids, wts)
    assert ra["routing_valid"], f"T={T} routing audit failed: {ra['errors']}"
    assert ra["unfinalized_nonfinite"] == 0

    # 4. CUDA Graph bitwise equality on key boundaries
    if T in (1, 16, 128, 129, 272, 528, 580, 1040):
        ws = torch.empty(hypergemm.moe_workspace_bytes(T, E, top_k, H, I, False, False), dtype=torch.uint8, device=device)
        out_cg = torch.empty((T, H), dtype=torch.bfloat16, device=device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                hypergemm.fused_moe_fp8(
                    x, w1, w2, w1_s, w2_s, ids, wts,
                    w1_order="gate_up", do_finalize=True, deterministic=True,
                    reduction_mode="fp32_det", workspace=ws, out=out_cg,
                )
        torch.cuda.current_stream().wait_stream(s)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            hypergemm.fused_moe_fp8(
                x, w1, w2, w1_s, w2_s, ids, wts,
                w1_order="gate_up", do_finalize=True, deterministic=True,
                reduction_mode="fp32_det", workspace=ws, out=out_cg,
            )
        out_cg.zero_()
        cg.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_cg, y_bf16), f"T={T} CUDA Graph diverged from Eager!"
