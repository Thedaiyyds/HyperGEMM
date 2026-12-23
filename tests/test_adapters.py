"""Adapter and torch.ops meta-kernel smoke tests for HyperGEMM (M5).

1. `HyperGemmFp8MoERunner`: tested directly against the real installed `flashinfer`
   0.7.8 `MoERunner` API (`MoEConfig`, `MoEActivationPack`, `MoEWeightPack`).
2. `HyperGemmFusedMoEExperts`: tested against a lightweight local contract mock
   matching `vLLM@8d681637ea60` `FusedMoEExpertsModular`. NOTE: the mock is for
   **local development validation only**; real end-to-end vLLM verification on
   `Qwen/Qwen3-30B-A3B-FP8` runs via `benchmarks/e2e_vllm_qwen3.sh` on a 96 GB
   RTX PRO 6000 Blackwell (or 2x RTX 5090 TP=2).
3. `FakeTensorMode` meta-kernel sweep across all core `torch.ops.hypergemm.*` ops.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import hypergemm
from hypergemm.adapters.vllm import HyperGemmFusedMoEExperts, fp8_linear
from tests.ref import check_metrics, quant_fp8_1x128, quant_fp8_128x128, ref_fused_moe_fp32


def _make_moe_tensors(T: int, E: int, k: int, H: int, I: int, seed: int = 11):
    torch.manual_seed(seed)
    x = torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.5
    w1, w1s = quant_fp8_128x128(torch.randn((E, 2 * I, H), device="cuda", dtype=torch.bfloat16) * 0.05)
    w2, w2s = quant_fp8_128x128(torch.randn((E, H, I), device="cuda", dtype=torch.bfloat16) * 0.05)
    scores = torch.randn((T, E), device="cuda", dtype=torch.float32)
    vals, ids = torch.topk(scores, k, dim=-1)
    wts = torch.softmax(vals, dim=-1).contiguous()
    ids = ids.to(torch.int32).contiguous()
    return x, w1, w2, w1s, w2s, ids, wts


# ---------------------------------------------------------------------------
# 1. Real FlashInfer 0.7.8 MoERunner adapter tests
# ---------------------------------------------------------------------------


def test_flashinfer_runner_real_api_kn_alias_and_native_nk():
    fi_api = pytest.importorskip("flashinfer.fused_moe.api")
    fi_runners = pytest.importorskip("flashinfer.fused_moe.runners")
    from hypergemm.adapters.flashinfer import HyperGemmFp8MoERunner

    assert issubclass(HyperGemmFp8MoERunner, fi_runners.MoERunner)

    # Use non-square scale blocks (H=256, I=384 -> H != I and H != 2*I) to catch NK/KN transposition.
    T, E_global, E_local, offset, k, H, I = 37, 8, 4, 2, 2, 256, 384
    x, w1_gu, w2, w1s_gu, w2s, _, wts = _make_moe_tensors(T, E_local, k, H, I, seed=21)
    ids_global = torch.randint(0, E_global, (T, k), device="cuda", dtype=torch.int32)
    # FlashInfer canonical layout is [up, gate] along dim 1.
    w1_ug = torch.cat([w1_gu[:, I:], w1_gu[:, :I]], dim=1).contiguous()
    ib = I // 128
    w1s_ug_nk = torch.cat([w1s_gu[:, ib:], w1s_gu[:, :ib]], dim=1).contiguous()
    # FlashInfer 0.7.8 `sm12x_fp8` weight view uses KN scales: [E, K//128, N//128].
    w1s_ug_kn = w1s_ug_nk.transpose(1, 2).contiguous()
    w2s_kn = w2s.transpose(1, 2).contiguous()

    weights_sm12x = fi_api.MoEWeightPack(
        native_views={
            "sm12x_fp8": {
                "w1_weight": w1_ug,
                "w1_weight_sf": w1s_ug_kn,
                "w2_weight": w2,
                "w2_weight_sf": w2s_kn,
            }
        }
    )
    weights_native = fi_api.MoEWeightPack(
        native_views={
            "hypergemm_fp8": {
                "w1_weight": w1_ug,
                "w1_weight_sf": w1s_ug_nk,
                "w2_weight": w2,
                "w2_weight_sf": w2s,
            }
        }
    )

    cfg = fi_api.MoEConfig(
        routing=fi_api.RoutingConfig(num_experts=E_global, top_k=k),
        quant=fi_api.QuantConfig(
            weight=fi_api.QuantFormat.DeepSeekFp8,
            activation=fi_api.QuantFormat.DeepSeekFp8,
            output=fi_api.QuantFormat.BF16,
        ),
        experts=fi_api.ExpertConfig(
            intermediate_size=I, local_expert_offset=offset, local_num_experts=E_local
        ),
        activation=fi_api.SwiGLU(),
        finalize=fi_api.MoEFinalizeConfig(do_finalize=True),
    )
    runner = HyperGemmFp8MoERunner(cfg, torch.device("cuda"))
    runner.check_support()
    runner.build()

    act = fi_api.MoEActivationPack(
        hidden_states_q=x,
        hidden_states_scale=None,
        topk_ids=ids_global,
        topk_weights=wts,
        routing_input_mode=fi_api.RoutingInputMode.PackedPrecomputed,
    )
    # Non-FP32 topk_weights must be rejected by accepts() before pack_inputs().
    act_bf16_w = fi_api.MoEActivationPack(
        hidden_states_q=x,
        hidden_states_scale=None,
        topk_ids=ids_global,
        topk_weights=wts.to(torch.bfloat16),
        routing_input_mode=fi_api.RoutingInputMode.PackedPrecomputed,
    )
    assert not runner.accepts(act_bf16_w, weights_sm12x)

    assert runner.accepts(act, weights_sm12x)
    assert runner.accepts(act, weights_native)
    # Pack both before forwarding to confirm per-call w_scale_layout carries on packed inputs.
    packed_kn = runner.pack_inputs(act, weights_sm12x)
    packed_nk = runner.pack_inputs(act, weights_native)
    assert runner.get_valid_tactics(packed_kn, None) == [-1]
    got_kn = runner.forward(packed_kn)
    got_nk = runner.forward(packed_nk)
    ref = ref_fused_moe_fp32(x, w1_gu, w2, w1s_gu, w2s, ids_global, wts, local_expert_offset=offset)
    check_metrics(got_kn, ref, rel_l2_max=5e-3, cos_min=0.9999)
    torch.testing.assert_close(got_kn, got_nk, atol=0.0, rtol=0.0)

    # Pre-quantized FP8 input through FlashInfer runner
    xq, xs = quant_fp8_1x128(x)
    act_pq = fi_api.MoEActivationPack(
        hidden_states_q=xq,
        hidden_states_scale=xs,
        topk_ids=ids_global,
        topk_weights=wts,
        routing_input_mode=fi_api.RoutingInputMode.PackedPrecomputed,
    )
    assert runner.accepts(act_pq, weights_sm12x)
    got_pq = runner.forward(runner.pack_inputs(act_pq, weights_sm12x))
    check_metrics(got_pq, ref, rel_l2_max=5e-3, cos_min=0.9999)


def test_flashinfer_runner_rejects_unsupported_configs():
    fi_api = pytest.importorskip("flashinfer.fused_moe.api")
    from hypergemm.adapters.flashinfer import HyperGemmFp8MoERunner

    # Non-default SwiGLU alpha/beta
    cfg_bad_act = fi_api.MoEConfig(
        routing=fi_api.RoutingConfig(num_experts=4, top_k=2),
        quant=fi_api.QuantConfig(
            weight=fi_api.QuantFormat.DeepSeekFp8,
            activation=fi_api.QuantFormat.DeepSeekFp8,
            output=fi_api.QuantFormat.BF16,
        ),
        experts=fi_api.ExpertConfig(intermediate_size=256),
        activation=fi_api.SwiGLU(alpha=1.702, beta=1.0),
    )
    r = HyperGemmFp8MoERunner(cfg_bad_act, torch.device("cuda"))
    with pytest.raises(NotImplementedError):
        r.check_support()

    # Clamped SwiGLU limit
    cfg_bad_lim = fi_api.MoEConfig(
        routing=fi_api.RoutingConfig(num_experts=4, top_k=2),
        quant=fi_api.QuantConfig(
            weight=fi_api.QuantFormat.DeepSeekFp8,
            activation=fi_api.QuantFormat.DeepSeekFp8,
            output=fi_api.QuantFormat.BF16,
        ),
        experts=fi_api.ExpertConfig(intermediate_size=256),
        activation=fi_api.SwiGLU(limit=7.0),
    )
    with pytest.raises(NotImplementedError):
        HyperGemmFp8MoERunner(cfg_bad_lim, torch.device("cuda")).check_support()

    # do_finalize=False rejected (FlashInfer expects inverse-map tuple, matching SM12xFp8Runner)
    cfg_unfin = fi_api.MoEConfig(
        routing=fi_api.RoutingConfig(num_experts=4, top_k=2),
        quant=fi_api.QuantConfig(
            weight=fi_api.QuantFormat.DeepSeekFp8,
            activation=fi_api.QuantFormat.DeepSeekFp8,
            output=fi_api.QuantFormat.BF16,
        ),
        experts=fi_api.ExpertConfig(intermediate_size=256),
        finalize=fi_api.MoEFinalizeConfig(do_finalize=False),
    )
    with pytest.raises(NotImplementedError):
        HyperGemmFp8MoERunner(cfg_unfin, torch.device("cuda")).check_support()

    # swizzled_scale_factors=True rejected
    cfg_swz = fi_api.MoEConfig(
        routing=fi_api.RoutingConfig(num_experts=4, top_k=2),
        quant=fi_api.QuantConfig(
            weight=fi_api.QuantFormat.DeepSeekFp8,
            activation=fi_api.QuantFormat.DeepSeekFp8,
            output=fi_api.QuantFormat.BF16,
            swizzled_scale_factors=True,
        ),
        experts=fi_api.ExpertConfig(intermediate_size=256),
    )
    with pytest.raises(NotImplementedError):
        HyperGemmFp8MoERunner(cfg_swz, torch.device("cuda")).check_support()


# ---------------------------------------------------------------------------
# 2. vLLM adapter contract mock tests (local dev-only; real E2E is cloud-gated)
# ---------------------------------------------------------------------------


def test_vllm_adapter_contract_mock_bf16_prequant_and_expert_map():
    """Local dev-only contract mock matching vLLM@8d681637 FusedMoEExpertsModular."""
    T, E_global, E_local, k, H, I = 41, 8, 3, 2, 256, 256
    x, w1, w2, w1s, w2s, _, wts = _make_moe_tensors(T, E_local, k, H, I, seed=33)
    # Non-contiguous EPLB-style expert_map: global {1, 4, 7} -> local {0, 1, 2}, rest -1.
    expert_map = torch.tensor([-1, 0, -1, -1, 1, -1, -1, 2], device="cuda", dtype=torch.int32)
    # Include negative (-1) padded and OOB topk_ids to verify safe masking (must not read emap[-1] or OOB).
    ids_global = torch.randint(0, E_global, (T, k), device="cuda", dtype=torch.int64)
    ids_global[0, :] = -1
    ids_global[1, 0] = -1
    ids_global[2, 1] = E_global + 5
    valid = (ids_global >= 0) & (ids_global < E_global)
    ids_local = torch.where(valid, expert_map[ids_global.clamp(0, E_global - 1)], -1)

    moe_cfg = SimpleNamespace(in_dtype=torch.bfloat16)
    quant_cfg = SimpleNamespace(
        block_shape=[128, 128],
        quant_dtype=torch.float8_e4m3fn,
        w1_scale=w1s,
        w2_scale=w2s,
    )
    experts = HyperGemmFusedMoEExperts(moe_cfg, quant_cfg)
    assert experts._supports_current_device() is True
    assert experts._supports_quant_scheme("kFp8Static128BlockSym", "kFp8Dynamic128BlockSym") is True
    assert experts._supports_no_act_and_mul() is False
    assert experts._supports_parallel_config(SimpleNamespace(use_deepep_ll_kernels=True)) is False
    assert experts._supports_parallel_config(SimpleNamespace(use_deepep_ll_kernels=False)) is True

    ws13_shape, ws2_shape, out_shape = experts.workspace_shapes(
        T, 2 * I, H, k, E_global, E_local, None, "silu"
    )
    ws13 = torch.empty(ws13_shape, device="cuda", dtype=torch.bfloat16)
    ws2 = torch.empty(ws2_shape, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(out_shape, device="cuda", dtype=torch.bfloat16)

    experts.apply(
        out, x, w1, w2, wts, ids_global, "silu", E_global, expert_map, None, None, ws13, ws2, None, False
    )
    ref = ref_fused_moe_fp32(x, w1, w2, w1s, w2s, ids_local, wts)
    check_metrics(out, ref, rel_l2_max=5e-3, cos_min=0.9999)

    # Pre-quantized FP8 input + a1q_scale (vLLM modular_kernel standard path)
    xq, xs = quant_fp8_1x128(x)
    out_pq = torch.empty(out_shape, device="cuda", dtype=torch.bfloat16)
    experts.apply(
        out_pq, xq, w1, w2, wts, ids_global, "silu", E_global, expert_map, xs, None, ws13, ws2, None, False
    )
    check_metrics(out_pq, ref, rel_l2_max=5e-3, cos_min=0.9999)


def test_vllm_adapter_fp8_linear_helper():
    torch.manual_seed(44)
    x = torch.randn((3, 5, 256), device="cuda", dtype=torch.bfloat16) * 0.5
    w_bf16 = torch.randn((128, 256), device="cuda", dtype=torch.bfloat16) * 0.1
    xq, xs = quant_fp8_1x128(x.reshape(-1, 256))
    wq, ws = quant_fp8_128x128(w_bf16)
    bias = torch.randn((128,), device="cuda", dtype=torch.bfloat16) * 0.05
    got = fp8_linear(xq.reshape(3, 5, 256), wq, xs, ws, bias=bias)
    got_3ds = fp8_linear(xq.reshape(3, 5, 256), wq, xs.reshape(3, 5, 2), ws, bias=bias)
    ref = hypergemm.fp8_gemm_nt(xq, wq, xs, ws).reshape(3, 5, 128) + bias
    torch.testing.assert_close(got, ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(got_3ds, ref, atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 3. FakeTensorMode meta-kernel sweep across all core torch.ops.hypergemm ops
# ---------------------------------------------------------------------------


def test_all_core_ops_faketensor_meta():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        a = torch.empty((16, 256), device="cuda", dtype=torch.float8_e4m3fn)
        b = torch.empty((128, 256), device="cuda", dtype=torch.float8_e4m3fn)
        as_ = torch.empty((16, 2), device="cuda", dtype=torch.float32)
        bs_ = torch.empty((1, 2), device="cuda", dtype=torch.float32)
        y = torch.ops.hypergemm.fp8_gemm_nt(a, b, as_, bs_)
        assert y.shape == (16, 128) and y.dtype == torch.bfloat16

        bg = torch.empty((4, 128, 256), device="cuda", dtype=torch.float8_e4m3fn)
        bgs = torch.empty((4, 1, 2), device="cuda", dtype=torch.float32)
        moff = torch.empty((5,), device="cuda", dtype=torch.int32)
        yg = torch.ops.hypergemm.fp8_grouped_gemm_nt_contiguous(a, bg, as_, bgs, moff)
        assert yg.shape == (16, 128) and yg.dtype == torch.bfloat16

        am = torch.empty((4, 8, 256), device="cuda", dtype=torch.float8_e4m3fn)
        ams = torch.empty((4, 8, 2), device="cuda", dtype=torch.float32)
        mm = torch.empty((4,), device="cuda", dtype=torch.int32)
        ym = torch.ops.hypergemm.fp8_grouped_gemm_nt_masked(am, bg, ams, bgs, mm)
        assert ym.shape == (4, 8, 128) and ym.dtype == torch.bfloat16

        x = torch.empty((12, 256), device="cuda", dtype=torch.bfloat16)
        w1 = torch.empty((4, 512, 256), device="cuda", dtype=torch.float8_e4m3fn)
        w2 = torch.empty((4, 256, 256), device="cuda", dtype=torch.float8_e4m3fn)
        w1s = torch.empty((4, 4, 2), device="cuda", dtype=torch.float32)
        w2s = torch.empty((4, 2, 2), device="cuda", dtype=torch.float32)
        ids = torch.empty((12, 2), device="cuda", dtype=torch.int32)
        wts = torch.empty((12, 2), device="cuda", dtype=torch.float32)
        ymoe = torch.ops.hypergemm.fused_moe_fp8(x, w1, w2, w1s, w2s, ids, wts)
        assert ymoe.shape == (12, 256) and ymoe.dtype == torch.bfloat16


def test_fused_moe_alignment_aliasing_and_bounds():
    x, w1, w2, w1s, w2s, ids, wts = _make_moe_tensors(8, 2, 2, 128, 128, seed=55)
    need = hypergemm.moe_workspace_bytes(8, 2, 2, 128, 128, False, False)
    ws_buf = torch.empty((need + 32,), device="cuda", dtype=torch.uint8)
    # Misaligned workspace (offset +1 byte)
    with pytest.raises(RuntimeError):
        hypergemm.fused_moe_fp8(x, w1, w2, w1s, w2s, ids, wts, workspace=ws_buf[1 : 1 + need])
    # Overlapping out_token_map / out_m_offsets
    fc2 = torch.empty((16, 128), device="cuda", dtype=torch.bfloat16)
    shared = torch.empty((32,), device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError):
        hypergemm.fused_moe_fp8(
            x, w1, w2, w1s, w2s, ids, wts, do_finalize=False, out=(fc2, shared[:16], shared[:3])
        )
    # Negative moe_workspace_bytes rejected
    with pytest.raises(RuntimeError):
        hypergemm.moe_workspace_bytes(-1, 2, 2, 128, 128, False, False)
    # Non-tuple out when do_finalize=False rejected with TypeError
    with pytest.raises(TypeError):
        hypergemm.fused_moe_fp8(x, w1, w2, w1s, w2s, ids, wts, do_finalize=False, out=shared)
