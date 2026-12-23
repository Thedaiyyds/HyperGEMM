#!/usr/bin/env python3
"""M8.2 Requirement 5 Audit:
1. Exact UE8M0 scale rounding direction (ceil vs floor vs nearest), call path, and real scales
   across vLLM 0.35.0 C++/Triton quantization kernels and DeepGEMM weight requantization.
2. Step-by-step trace of real Qwen3 Layer 2 pos=0 (top expert 92) SwiGLU 336.28 -> 320.00
   separating intermediate BF16 rounding from UE8M0 power-of-two scaling and FP8 E4M3 grid tie-breaking.
3. Exact quantization-error analysis of UE8M0 power-of-two scaling (variable binade underutilization
   in [1.0, 2.0), NOT fixed 1-bit mantissa loss).
4. Exact backend / kernel path switches when VLLM_USE_DEEP_GEMM_E8M0=0 vs 1 for both
   TritonExperts and TritonOrDeepGemmExperts / DeepGemmExperts at T=14 and T=144 on SM120.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "m8_1_rca"))
from task2_3_real_layer0_3path import (
    dequant_block_fp8,
    load_raw_layer_experts,
    reconstruct_layer_pre_moe,
)
from task4_branch_and_perm import fp64_moe_ref_selected_rows


def probe_ue8m0_rounding_and_swiglu(device: torch.device) -> Dict[str, Any]:
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
        per_token_group_quant_fp8_packed_for_deepgemm,
        silu_mul_quant_fp8_packed_triton,
    )
    from vllm.utils.deep_gemm import (
        DeepGemmQuantScaleFMT,
        is_deep_gemm_e8m0_used,
        per_block_cast_to_fp8,
    )

    test_absmax = [
        224.0,          # raw_scale = 0.5000 (exact 2^-1)
        448.0 * 0.501,  # raw_scale = 0.5010 (just above 2^-1 -> ceil=1.0, ratio=1.996x)
        448.0 * 0.625,  # raw_scale = 0.6250 (ratio=1.6x)
        448.0 * 0.749,  # raw_scale = 0.7490
        336.0,          # raw_scale = 0.7500 (exact BF16 of 336.28)
        336.28,         # raw_scale = 0.750625 (exact FP32 of L2 pos=0 expert 92)
        448.0 * 0.999,  # raw_scale = 0.9990 (ratio=1.001x)
        448.0,          # raw_scale = 1.0000 (exact 2^0)
        448.0 * 1.001,  # raw_scale = 1.0010 (just above 2^0 -> ceil=2.0)
    ]

    x_fp32 = torch.zeros((len(test_absmax), 128), device=device, dtype=torch.float32)
    for i, v in enumerate(test_absmax):
        x_fp32[i, 0] = v
    x_bf16 = x_fp32.to(torch.bfloat16)

    q_f32_from_f32, s_f32_from_f32 = per_token_group_quant_fp8(x_fp32, 128, use_ue8m0=False)
    q_u8_from_f32, s_u8_from_f32 = per_token_group_quant_fp8(x_fp32, 128, use_ue8m0=True)
    q_f32_from_bf16, s_f32_from_bf16 = per_token_group_quant_fp8(x_bf16, 128, use_ue8m0=False)
    q_u8_from_bf16, s_u8_from_bf16 = per_token_group_quant_fp8(x_bf16, 128, use_ue8m0=True)
    q_pk_from_bf16, s_pk_from_bf16 = per_token_group_quant_fp8_packed_for_deepgemm(x_bf16, 128, use_ue8m0=True)

    # Weight block requantization path used by DeepGEMM (per_block_cast_to_fp8)
    w_probe_rows = []
    for v in [224.0, 448.0 * 0.501, 336.28, 448.0 * 0.999]:
        w = torch.zeros((128, 128), device=device, dtype=torch.float32)
        w[0, 0] = v
        wq_u8, ws_u8 = per_block_cast_to_fp8(w, [128, 128], use_ue8m0=True)
        wq_f32, ws_f32 = per_block_cast_to_fp8(w, [128, 128], use_ue8m0=False)
        w_probe_rows.append({
            "val": v,
            "raw_scale": v / 448.0,
            "fp32_scale": float(ws_f32[0, 0]),
            "ue8m0_scale": float(ws_u8[0, 0]),
            "expected_ceil_pow2": 2.0 ** math.ceil(math.log2(v / 448.0)),
            "is_ceil": math.isclose(float(ws_u8[0, 0]), 2.0 ** math.ceil(math.log2(v / 448.0)), rel_tol=0, abs_tol=0),
            "ue8m0_q0": float(wq_u8[0, 0].to(torch.float32)),
            "ue8m0_deq0": float(wq_u8[0, 0].to(torch.float32)) * float(ws_u8[0, 0]),
        })

    act_rows = []
    for i, v in enumerate(test_absmax):
        s_raw = v / 448.0
        exp_ceil = 2.0 ** math.ceil(math.log2(s_raw))
        bf16_v = float(x_bf16[i, 0])
        pk_exp = int(s_pk_from_bf16[i, 0].item() & 0xFF)
        pk_scale = 2.0 ** (pk_exp - 127)
        act_rows.append({
            "requested_val": v,
            "raw_scale_fp32": s_raw,
            "expected_ceil_pow2_fp32": exp_ceil,
            "scale_inflation_ratio": exp_ceil / s_raw,
            "fp32_in": {
                "s_fp32": float(s_f32_from_f32[i, 0]),
                "q_fp32": float(q_f32_from_f32[i, 0].to(torch.float32)),
                "deq_fp32": float(q_f32_from_f32[i, 0].to(torch.float32)) * float(s_f32_from_f32[i, 0]),
                "s_ue8m0": float(s_u8_from_f32[i, 0]),
                "is_ceil_pow2": math.isclose(float(s_u8_from_f32[i, 0]), exp_ceil, rel_tol=0, abs_tol=0),
                "q_ue8m0": float(q_u8_from_f32[i, 0].to(torch.float32)),
                "deq_ue8m0": float(q_u8_from_f32[i, 0].to(torch.float32)) * float(s_u8_from_f32[i, 0]),
            },
            "bf16_in": {
                "bf16_val": bf16_v,
                "s_fp32": float(s_f32_from_bf16[i, 0]),
                "q_fp32": float(q_f32_from_bf16[i, 0].to(torch.float32)),
                "deq_fp32": float(q_f32_from_bf16[i, 0].to(torch.float32)) * float(s_f32_from_bf16[i, 0]),
                "s_ue8m0": float(s_u8_from_bf16[i, 0]),
                "q_ue8m0": float(q_u8_from_bf16[i, 0].to(torch.float32)),
                "deq_ue8m0": float(q_u8_from_bf16[i, 0].to(torch.float32)) * float(s_u8_from_bf16[i, 0]),
                "packed_exp_byte": pk_exp,
                "packed_scale": pk_scale,
                "q_packed": float(q_pk_from_bf16[i, 0].to(torch.float32)),
                "deq_packed": float(q_pk_from_bf16[i, 0].to(torch.float32)) * pk_scale,
            },
        })

    return {
        "default_sm120_is_deep_gemm_e8m0_used": bool(is_deep_gemm_e8m0_used()),
        "default_sm120_scale_fmt": str(DeepGemmQuantScaleFMT.from_oracle()),
        "vllm_call_paths": {
            "a1_triton_e8m0_on": "QuantFP8 -> per_token_group_quant_fp8(use_ue8m0=None -> is_deep_gemm_e8m0_used()=True) -> torch.ops._C.per_token_group_fp8_quant(..., use_ue8m0=True)",
            "a1_triton_e8m0_off": "QuantFP8 -> per_token_group_quant_fp8(use_ue8m0=None -> False) -> torch.ops._C.per_token_group_fp8_quant(..., use_ue8m0=False)",
            "a2_triton_e8m0_on": "TritonExperts.apply else-branch: torch.ops._C.silu_and_mul (writes BF16 intermediate_cache2) -> moe_kernel_quantize_input -> torch.ops._C.per_token_group_fp8_quant(..., use_ue8m0=True)",
            "a2_triton_e8m0_off": "TritonExperts.apply elif-branch (not is_deep_gemm_e8m0_used()): ops.silu_and_mul_per_block_quant (fused FP32 SwiGLU + FP32 scale, NO intermediate BF16 round-trip!)",
            "a1_deepgemm_e8m0_on": "QuantFP8 -> per_token_group_quant_fp8_packed_for_deepgemm -> torch.ops._C.per_token_group_fp8_quant_packed (ceil to UE8M0 packed int32)",
            "a2_deepgemm_e8m0_on": "DeepGemmExperts._act_mul_quant -> silu_mul_quant_fp8_packed_triton (fp8_utils.py:211 explicitly executes y = y.to(tl.bfloat16).to(tl.float32) before ceil(log2(absmax/448)) UE8M0 quant!)",
            "w_deepgemm_e8m0_on": "prepare_fp8_moe_layer_for_deepgemm -> requant_weight_ue8m0_inplace -> per_block_cast_to_fp8(..., use_ue8m0=True) -> _ceil_to_ue8m0(x_amax/448)",
            "docstring_discrepancy": "vllm fp8_utils.py:552 docstring erroneously says 'round each scale down to a power of two', whereas all actual C++/Triton/DeepGEMM implementations round UP via ceil(log2(scale_raw)) -> 2^ceil(log2(scale_raw)) >= scale_raw.",
        },
        "synthetic_activation_probes": act_rows,
        "synthetic_weight_probes": w_probe_rows,
    }


def trace_real_l2_pos0_expert92(snapshot_dir: str, quality_dir: str, device: torch.device) -> Dict[str, Any]:
    """Trace EVERY step of real Qwen3 Layer 2 pos=0 top-expert SwiGLU 336.28 -> 320.00."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
        silu_mul_quant_fp8_packed_triton,
    )

    cfg = json.load(open(os.path.join(snapshot_dir, "config.json")))
    shard1 = os.path.join(snapshot_dir, "model-00001-of-00007.safetensors")
    gA = json.load(open(os.path.join(quality_dir, "greedy_A_native_auto.json")))
    seq0_ids = list(gA[0]["prompt_token_ids"])
    E = int(cfg["num_experts"])

    with safe_open(shard1, framework="pt", device="cpu") as sf:
        h = sf.get_tensor("model.embed_tokens.weight")[torch.tensor(seq0_ids, dtype=torch.long)].to(
            device=device, dtype=torch.bfloat16
        )
        # Advance Ref_Unquant cleanly through L0, L1 to reach real L2 pre-MoE input
        for l in range(2):
            pre = reconstruct_layer_pre_moe(sf, l, h, cfg, device)
            w1, w2, w1s, w2s, _ = load_raw_layer_experts(sf, l, E, device)
            ref = fp64_moe_ref_selected_rows(
                pre["x_moe_in"], w1, w2, w1s, w2s, pre["topk_ids"], pre["topk_weights"], list(range(len(seq0_ids)))
            )
            y = ref["out_unquant_fp64"].to(torch.bfloat16)
            h = (pre["residual_post_attn"].to(torch.float32) + y.to(torch.float32)).to(torch.bfloat16)
            del w1, w2, w1s, w2s
            torch.cuda.empty_cache()

        # Layer 2 pre-MoE
        pre2 = reconstruct_layer_pre_moe(sf, 2, h, cfg, device)
        x0_bf16 = pre2["x_moe_in"][0:1]  # [1, 2048]
        top_ids = pre2["topk_ids"][0].tolist()
        top_wts = pre2["topk_weights"][0].tolist()
        e_top = top_ids[0]  # should be expert 92!

        p = f"model.layers.2.mlp.experts.{e_top}"
        gw = sf.get_tensor(f"{p}.gate_proj.weight").to(device)
        gs = sf.get_tensor(f"{p}.gate_proj.weight_scale_inv").to(device)
        uw = sf.get_tensor(f"{p}.up_proj.weight").to(device)
        us = sf.get_tensor(f"{p}.up_proj.weight_scale_inv").to(device)

    w_gate = dequant_block_fp8(gw, gs).to(torch.float64)
    w_up = dequant_block_fp8(uw, us).to(torch.float64)

    # Exact FP64 FC1 on unquantized x0_bf16 vs exact FP32-block quantized a1 vs UE8M0 quantized a1
    a1_q_f32, a1_s_f32 = per_token_group_quant_fp8(x0_bf16, 128, use_ue8m0=False)
    a1_q_u8, a1_s_u8 = per_token_group_quant_fp8(x0_bf16, 128, use_ue8m0=True)
    x0_deq_f32 = (a1_q_f32.to(torch.float64).view(16, 128) * a1_s_f32.to(torch.float64).view(16, 1)).view(1, 2048)
    x0_deq_u8 = (a1_q_u8.to(torch.float64).view(16, 128) * a1_s_u8.to(torch.float64).view(16, 1)).view(1, 2048)

    # Compute FC1 outputs (gate, up) under ALL THREE upstream a1 regimes:
    #   (i) unquant_x0, (ii) a1_fp32_quant, (iii) a1_ue8m0_quant
    a1_regimes_at_peak: Dict[str, Any] = {}
    for rname, xin in [
        ("unquant_x0", x0_bf16.to(torch.float64)),
        ("a1_fp32_quant", x0_deq_f32),
        ("a1_ue8m0_quant", x0_deq_u8),
    ]:
        g_r = (xin @ w_gate.t()).squeeze(0).to(torch.float32)
        u_r = (xin @ w_up.t()).squeeze(0).to(torch.float32)
        sw_r_fp32 = F.silu(g_r) * u_r
        sw_r_bf16 = sw_r_fp32.to(torch.bfloat16)
        fc1_r_bf16 = torch.cat([g_r, u_r], dim=0).to(torch.bfloat16).unsqueeze(0).contiguous()
        mid_r_bf16 = torch.empty((1, 768), device=device, dtype=torch.bfloat16)
        torch.ops._C.silu_and_mul(mid_r_bf16, fc1_r_bf16)
        q1, s1 = per_token_group_quant_fp8(sw_r_fp32.unsqueeze(0), 128, use_ue8m0=True)
        q2, s2 = per_token_group_quant_fp8(sw_r_bf16.unsqueeze(0), 128, use_ue8m0=True)
        q3, s3 = per_token_group_quant_fp8(mid_r_bf16, 128, use_ue8m0=True)
        idx0 = int(sw_r_fp32.abs().argmax().item())
        blk0 = idx0 // 128
        a1_regimes_at_peak[rname] = {
            "peak_channel": idx0,
            "gate_fp32": float(g_r[idx0]),
            "up_fp32": float(u_r[idx0]),
            "gate_bf16": float(g_r[idx0].to(torch.bfloat16)),
            "up_bf16": float(u_r[idx0].to(torch.bfloat16)),
            "swiglu_fp32": float(sw_r_fp32[idx0]),
            "swiglu_direct_bf16": float(sw_r_bf16[idx0]),
            "swiglu_fc1bf16_silu_bf16": float(mid_r_bf16[0, idx0]),
            "ue8m0_from_fp32_no_bf16": {"scale": float(s1[0, blk0]), "deq": float(q1[0, idx0].to(torch.float32)) * float(s1[0, blk0])},
            "ue8m0_from_direct_bf16": {"scale": float(s2[0, blk0]), "deq": float(q2[0, idx0].to(torch.float32)) * float(s2[0, blk0])},
            "ue8m0_from_fc1bf16_silu_bf16": {"scale": float(s3[0, blk0]), "deq": float(q3[0, idx0].to(torch.float32)) * float(s3[0, blk0])},
        }

    gate_fp64 = (x0_deq_f32 @ w_gate.t()).squeeze(0)  # [768]
    up_fp64 = (x0_deq_f32 @ w_up.t()).squeeze(0)      # [768]

    # Exact FP32 SwiGLU (HyperGEMM computes FC1 in FP32 accum -> SwiGLU in FP32 registers -> FP8 quant!)
    gate_f32 = gate_fp64.to(torch.float32)
    up_f32 = up_fp64.to(torch.float32)
    swiglu_exact_fp32 = F.silu(gate_f32) * up_f32  # [768]

    # What Triton / DeepGEMM receive as FC1 output buffer: BF16 [1, 1536]
    fc1_out_bf16 = torch.cat([gate_f32, up_f32], dim=0).to(torch.bfloat16).unsqueeze(0).contiguous()  # [1, 1536]
    fc1_gate_bf16 = fc1_out_bf16[0, :768].to(torch.float32)
    fc1_up_bf16 = fc1_out_bf16[0, 768:].to(torch.float32)
    swiglu_from_bf16_fc1_fp32 = F.silu(fc1_gate_bf16) * fc1_up_bf16

    # Path A: HyperGEMM-style (FP32 SwiGLU directly -> exact FP32 1x128 quant, no intermediate BF16)
    q_hg_like, s_hg_like = per_token_group_quant_fp8(swiglu_exact_fp32.unsqueeze(0), 128, use_ue8m0=False)
    # Path B: FP32 SwiGLU directly -> UE8M0 1x128 quant (NO intermediate BF16!)
    q_fp32_u8, s_fp32_u8 = per_token_group_quant_fp8(swiglu_exact_fp32.unsqueeze(0), 128, use_ue8m0=True)
    # Path C: Triton E8M0=0 (BF16 FC1 out -> ops.silu_and_mul_per_block_quant: fused FP32 SwiGLU + FP32 scale)
    q_trit_off, s_trit_off = ops.silu_and_mul_per_block_quant(fc1_out_bf16, group_size=128, quant_dtype=torch.float8_e4m3fn)
    # Path D: Triton E8M0=1 (BF16 FC1 out -> torch.ops._C.silu_and_mul -> BF16 mid -> per_token_group_quant_fp8(use_ue8m0=True))
    mid_bf16 = torch.empty((1, 768), device=device, dtype=torch.bfloat16)
    torch.ops._C.silu_and_mul(mid_bf16, fc1_out_bf16)
    q_trit_on, s_trit_on = per_token_group_quant_fp8(mid_bf16, 128, use_ue8m0=True)
    # Path D2: Unfused BF16 mid -> exact FP32 scale (isolates pure BF16 intermediate effect without UE8M0!)
    q_midbf16_f32s, s_midbf16_f32s = per_token_group_quant_fp8(mid_bf16, 128, use_ue8m0=False)
    # Path E: DeepGEMM E8M0=1 (BF16 FC1 out -> silu_mul_quant_fp8_packed_triton, which explicitly rounds y to BF16 before UE8M0!)
    q_dg_on, s_dg_pk = silu_mul_quant_fp8_packed_triton(fc1_out_bf16, group_size=128)
    s_dg_bytes = []
    for blk in range(6):
        pack_idx = blk // 4
        byte_idx = blk % 4
        exp_b = int((s_dg_pk[0, pack_idx].item() >> (8 * byte_idx)) & 0xFF)
        s_dg_bytes.append((exp_b, 2.0 ** (exp_b - 127)))

    # Locate peak channel across the 768 intermediate channels
    peak_idx = int(swiglu_exact_fp32.abs().argmax().item())
    peak_blk = peak_idx // 128

    def deq_at(q_t: torch.Tensor, s_val: float, idx: int) -> Dict[str, float]:
        qv = float(q_t[0, idx].to(torch.float32))
        dq = qv * s_val
        ref_v = float(swiglu_exact_fp32[idx])
        return {
            "scale": s_val,
            "q_fp8": qv,
            "deq": dq,
            "abs_err_vs_exact_fp32": abs(dq - ref_v),
            "rel_err_vs_exact_fp32": abs(dq - ref_v) / max(abs(ref_v), 1e-12),
        }

    # Summarize all 6 blocks (each 128 cols) + peak channel breakdown
    blocks_summary = []
    for blk in range(6):
        sl = slice(blk * 128, (blk + 1) * 128)
        b_exact = swiglu_exact_fp32[sl]
        b_mid = mid_bf16[0, sl].to(torch.float32)
        amax_exact = float(b_exact.abs().max())
        amax_mid = float(b_mid.abs().max())
        raw_s = amax_exact / 448.0
        u8_s = float(s_trit_on[0, blk])
        blocks_summary.append({
            "block": blk,
            "amax_exact_fp32": amax_exact,
            "amax_mid_bf16": amax_mid,
            "raw_scale_fp32": raw_s,
            "ue8m0_scale": u8_s,
            "scale_inflation_ratio": u8_s / max(raw_s, 1e-30),
            "dg_packed_exp_byte": s_dg_bytes[blk][0],
            "dg_packed_scale": s_dg_bytes[blk][1],
            "rel_l2_hg_fp32s_vs_exact": float(torch.linalg.norm(q_hg_like[0, sl].to(torch.float32) * float(s_hg_like[0, blk]) - b_exact) / torch.linalg.norm(b_exact)),
            "rel_l2_fp32_to_ue8m0_no_bf16_vs_exact": float(torch.linalg.norm(q_fp32_u8[0, sl].to(torch.float32) * float(s_fp32_u8[0, blk]) - b_exact) / torch.linalg.norm(b_exact)),
            "rel_l2_bf16mid_to_fp32s_vs_exact": float(torch.linalg.norm(q_midbf16_f32s[0, sl].to(torch.float32) * float(s_midbf16_f32s[0, blk]) - b_exact) / torch.linalg.norm(b_exact)),
            "rel_l2_triton_e8m0_off_vs_exact": float(torch.linalg.norm(q_trit_off[0, sl].to(torch.float32) * float(s_trit_off[0, blk]) - b_exact) / torch.linalg.norm(b_exact)),
            "rel_l2_triton_e8m0_on_vs_exact": float(torch.linalg.norm(q_trit_on[0, sl].to(torch.float32) * float(s_trit_on[0, blk]) - b_exact) / torch.linalg.norm(b_exact)),
            "rel_l2_deepgemm_e8m0_on_vs_exact": float(torch.linalg.norm(q_dg_on[0, sl].to(torch.float32) * s_dg_bytes[blk][1] - b_exact) / torch.linalg.norm(b_exact)),
        })

    # Also check a1 block scales for Layer 2 pos=0 (16 blocks of 128)
    a1_blocks = []
    for blk in range(16):
        sf = float(a1_s_f32[0, blk])
        su = float(a1_s_u8[0, blk])
        a1_blocks.append({
            "block": blk,
            "absmax": float(x0_bf16[0, blk * 128 : (blk + 1) * 128].abs().max()),
            "scale_fp32": sf,
            "scale_ue8m0": su,
            "ratio": su / max(sf, 1e-30),
        })

    peak_trace = {
        "layer": 2,
        "pos": 0,
        "top_expert_id": e_top,
        "top8_ids": top_ids,
        "top8_weights": top_wts,
        "peak_channel": peak_idx,
        "peak_block": peak_blk,
        "gate_fp32_from_fp64_fc1": float(gate_f32[peak_idx]),
        "up_fp32_from_fp64_fc1": float(up_f32[peak_idx]),
        "gate_bf16_fc1_out": float(fc1_gate_bf16[peak_idx]),
        "up_bf16_fc1_out": float(fc1_up_bf16[peak_idx]),
        "swiglu_exact_fp32": float(swiglu_exact_fp32[peak_idx]),
        "swiglu_from_bf16_fc1_in_fp32": float(swiglu_from_bf16_fc1_fp32[peak_idx]),
        "swiglu_after_cpp_silu_and_mul_bf16": float(mid_bf16[0, peak_idx]),
        "paths_at_peak_channel": {
            "1_hypergemm_like_fp32_swiglu_fp32_scale": deq_at(q_hg_like, float(s_hg_like[0, peak_blk]), peak_idx),
            "2_no_bf16_mid_fp32_swiglu_ue8m0_scale": deq_at(q_fp32_u8, float(s_fp32_u8[0, peak_blk]), peak_idx),
            "3_bf16_mid_with_fp32_scale": deq_at(q_midbf16_f32s, float(s_midbf16_f32s[0, peak_blk]), peak_idx),
            "4_triton_e8m0_off_fused_fp32_swiglu_fp32_scale": deq_at(q_trit_off, float(s_trit_off[0, peak_blk]), peak_idx),
            "5_triton_e8m0_on_bf16_mid_ue8m0_scale": deq_at(q_trit_on, float(s_trit_on[0, peak_blk]), peak_idx),
            "6_deepgemm_e8m0_on_bf16_mid_ue8m0_packed": deq_at(q_dg_on, s_dg_bytes[peak_blk][1], peak_idx),
        },
    }
    return {
        "a1_16_blocks": a1_blocks,
        "a1_upstream_regimes_at_peak": a1_regimes_at_peak,
        "a2_peak_channel_trace": peak_trace,
        "a2_all_6_blocks": blocks_summary,
    }


def probe_e8m0_toggle_subprocesses(snapshot_dir: str) -> Dict[str, Any]:
    """Run clean fresh-process checks for VLLM_USE_DEEP_GEMM_E8M0=1 vs 0 (because vLLM caches oracle)."""
    results = {}
    m8_1_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "m8_1_rca")
    code = r"""
import json, os, sys, torch
from safetensors import safe_open
sys.path.insert(0, sys.argv[2])
from task2_3_real_layer0_3path import build_and_load_real_vllm_layer
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used, DeepGemmQuantScaleFMT, is_deep_gemm_supported
from vllm.config import set_current_vllm_config
from vllm.forward_context import set_forward_context

snap = sys.argv[1]
cfg = json.load(open(os.path.join(snap, 'config.json')))
sf = safe_open(os.path.join(snap, 'model-00001-of-00007.safetensors'), framework='pt', device='cpu')
dev = torch.device('cuda:0')
out = {
    'env_VLLM_USE_DEEP_GEMM_E8M0': os.environ.get('VLLM_USE_DEEP_GEMM_E8M0'),
    'is_deep_gemm_supported': bool(is_deep_gemm_supported()),
    'is_deep_gemm_e8m0_used': bool(is_deep_gemm_e8m0_used()),
    'DeepGemmQuantScaleFMT': str(DeepGemmQuantScaleFMT.from_oracle()),
    'backends': {},
}
for mb in ['auto', 'deep_gemm', 'triton']:
    moe, re_mod, vcfg, info = build_and_load_real_vllm_layer(sf, 0, mb, cfg, dev)
    info.pop('_pre_tensors', None)
    fe = re_mod.quant_method.moe_kernel.fused_experts
    b_res = {
        'actual_fp8_backend': info['actual_fp8_backend'],
        'experts_cls': info['experts_cls'],
        'post_w13s_dtype': info['post_w13s_dtype'],
        'post_w13s_shape': info['post_w13s_shape'],
        'post_w2s_dtype': info['post_w2s_dtype'],
        'post_w2s_shape': info['post_w2s_shape'],
        'triton_a2_path': (
            'ops.silu_and_mul_per_block_quant (fused FP32 SwiGLU + FP32 scale)'
            if (type(fe).__name__ == 'TritonExperts' and not is_deep_gemm_e8m0_used())
            else ('unfused silu_and_mul (BF16 mid) + per_token_group_fp8_quant(use_ue8m0=True)'
                  if type(fe).__name__ == 'TritonExperts' else 'see_selected_per_T')
        ),
        'T_probes': {},
    }
    for T in [14, 144]:
        torch.manual_seed(0)
        x = torch.randn((T, 2048), device=dev, dtype=torch.bfloat16) * 0.1
        ids = torch.randint(0, 128, (T, 8), device=dev, dtype=torch.int32)
        wts = torch.full((T, 8), 0.125, device=dev, dtype=torch.float32)
        sel = type(fe._select_experts_impl(x, re_mod.w13_weight, re_mod.w2_weight)).__name__ if hasattr(fe, '_select_experts_impl') else type(fe).__name__
        try:
            with set_current_vllm_config(vcfg), set_forward_context(None, vcfg):
                y = re_mod.quant_method.apply(re_mod, x, wts, ids, None, None)
            torch.cuda.synchronize()
            b_res['T_probes'][str(T)] = {'status': 'OK', 'selected_experts_impl': sel, 'out_absmax': float(y.abs().max())}
        except Exception as e:
            b_res['T_probes'][str(T)] = {'status': 'ERROR', 'selected_experts_impl': sel, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
    out['backends'][mb] = b_res
    del moe, re_mod
    torch.cuda.empty_cache()
print('JSON_BEGIN')
print(json.dumps(out))
"""
    for val in ["1", "0"]:
        env = os.environ.copy()
        env["VLLM_USE_DEEP_GEMM_E8M0"] = val
        proc = subprocess.run([sys.executable, "-c", code, snapshot_dir, m8_1_dir], env=env, capture_output=True, text=True, check=True)
        payload = proc.stdout.split("JSON_BEGIN\n", 1)[1]
        results[f"VLLM_USE_DEEP_GEMM_E8M0={val}"] = json.loads(payload)
    return results


def main() -> None:
    import argparse
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot-dir", default=os.environ.get("HYPERGEMM_QWEN3_SNAPSHOT_DIR", ""))
    ap.add_argument("--quality-dir", default=os.environ.get("HYPERGEMM_M7_QUALITY_DIR", ""))
    ap.add_argument("--out", default=os.path.join(repo_root, "docs", "experiments", "m8_2_validation", "req5_ue8m0_and_paths_audit.json"))
    args = ap.parse_args()
    snapshot_dir = args.snapshot_dir
    quality_dir = args.quality_dir
    out_path = args.out
    if not snapshot_dir or not quality_dir:
        raise SystemExit("Pass --snapshot-dir and --quality-dir (or set HYPERGEMM_QWEN3_SNAPSHOT_DIR / HYPERGEMM_M7_QUALITY_DIR)")
    device = torch.device("cuda:0")

    report = {
        "ue8m0_rounding_and_call_paths": probe_ue8m0_rounding_and_swiglu(device),
        "real_l2_pos0_expert92_trace": trace_real_l2_pos0_expert92(snapshot_dir, quality_dir, device),
        "e8m0_toggle_backend_dispatch": probe_e8m0_toggle_subprocesses(snapshot_dir),
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    pt = report["real_l2_pos0_expert92_trace"]["a2_peak_channel_trace"]
    print(f"=== REAL L2 pos=0 Expert {pt['top_expert_id']} Peak Channel {pt['peak_channel']} (Block {pt['peak_block']}) ===")
    print(f"  gate_fp32={pt['gate_fp32_from_fp64_fc1']:.6f}, up_fp32={pt['up_fp32_from_fp64_fc1']:.6f}")
    print(f"  gate_bf16={pt['gate_bf16_fc1_out']:.6f}, up_bf16={pt['up_bf16_fc1_out']:.6f}")
    print(f"  swiglu_exact_fp32={pt['swiglu_exact_fp32']:.6f}")
    print(f"  swiglu_from_bf16_fc1_in_fp32={pt['swiglu_from_bf16_fc1_in_fp32']:.6f}")
    print(f"  swiglu_after_cpp_silu_and_mul_bf16={pt['swiglu_after_cpp_silu_and_mul_bf16']:.6f}")
    for k, v in pt["paths_at_peak_channel"].items():
        print(f"  {k:48s}: scale={v['scale']:.8f} q={v['q_fp8']:6.1f} deq={v['deq']:8.4f} rel_err={v['rel_err_vs_exact_fp32']:.4e}")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
