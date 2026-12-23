"""Comprehensive M6 edge-case correctness suite (strict, unrelaxed tolerances).

Covers:
1. Zero inputs (dense, grouped contiguous/masked, fused MoE; zero tensors, zero scales, empty shapes, all -1 topk_ids).
2. Extreme FP32 scales (very large, very small, subnormals, mixed dynamic range, canceling extreme scales).
3. a_scale_eps=0.0 across all Stage-0 and FC1 quant paths (all-zero inputs, partial-zero rows,
   zero SwiGLU output, subnormal inputs, normal inputs).
4. Empty experts (127/128 empty, first/middle/last active, alternating empty, boundary m_i=1/63/64/65/127/128/129,
   EP local_expert_offset leaving zero-hit tokens).
5. Extreme routing skew (100% single-expert collapse, top-k concentrated on 1/8 experts, Zipf alpha=2.0)
   across reduction modes, tile policies, and ALL_SCHED dynamic schedulers when compiled in.
"""
import os
import pytest
import torch

import hypergemm
from tests.ref import (
    check_metrics,
    quant_fp8_1x128,
    quant_fp8_128x128,
    ref_fp8_gemm_fp64,
    ref_fused_moe_fp32,
)

ALL_SCHED_ENABLED = os.environ.get("HYPERGEMM_EXPECT_ALL_SCHEDULERS", "0") == "1"


def _make_offsets(counts):
    off = [0]
    for c in counts:
        off.append(off[-1] + c)
    return torch.tensor(off, dtype=torch.int32, device="cuda")


def _make_moe_weights(E, H, I, scale=0.08, seed=100):
    torch.manual_seed(seed)
    w1, w1s = quant_fp8_128x128(torch.randn((E, 2 * I, H), device="cuda", dtype=torch.bfloat16) * scale)
    w2, w2s = quant_fp8_128x128(torch.randn((E, H, I), device="cuda", dtype=torch.bfloat16) * scale)
    return w1, w1s, w2, w2s


# ============================================================================
# 1. Zero Inputs
# ============================================================================

@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("zero_what", ["a", "b", "a_scale", "b_scale", "all"])
def test_dense_zero_inputs(out_dtype, zero_what):
    torch.manual_seed(1)
    M, N, K = 73, 256, 256
    aq, a_s = quant_fp8_1x128(torch.randn((M, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((N, K), device="cuda", dtype=torch.bfloat16))
    if zero_what in ("a", "all"):
        aq = torch.zeros((M, K), device="cuda", dtype=torch.float8_e4m3fn)
    if zero_what in ("b", "all"):
        bq = torch.zeros((N, K), device="cuda", dtype=torch.float8_e4m3fn)
    if zero_what in ("a_scale", "all"):
        a_s = torch.zeros_like(a_s)
    if zero_what in ("b_scale", "all"):
        b_s = torch.zeros_like(b_s)
    got = hypergemm.fp8_gemm_nt(aq, bq, a_s, b_s, out_dtype=out_dtype)
    assert not torch.isnan(got).any() and not torch.isinf(got).any()
    assert torch.equal(got, torch.zeros_like(got))


def test_grouped_zero_inputs_and_all_empty():
    E, N, K = 8, 256, 256
    M_cap = 160
    aq = torch.zeros((M_cap, K), device="cuda", dtype=torch.float8_e4m3fn)
    bq = torch.zeros((E, N, K), device="cuda", dtype=torch.float8_e4m3fn)
    a_s = torch.zeros((M_cap, K // 128), device="cuda", dtype=torch.float32)
    b_s = torch.zeros((E, N // 128, K // 128), device="cuda", dtype=torch.float32)

    # Non-empty offsets with zero data/scales
    m_off = _make_offsets([0, 33, 0, 127, 0, 0, 0, 0])
    got = hypergemm.fp8_grouped_gemm_nt_contiguous(aq, bq, a_s, b_s, m_off, out_dtype=torch.float32)
    assert not torch.isnan(got).any() and not torch.isinf(got).any()
    assert torch.equal(got, torch.zeros_like(got))

    # All-empty offsets: must not write/crash; pre-filled out stays untouched
    m_zero = torch.zeros((E + 1,), dtype=torch.int32, device="cuda")
    out_sentinel = torch.full((M_cap, N), 7.5, device="cuda", dtype=torch.float32)
    policies = ["auto", "static_128", "static_16"]
    if ALL_SCHED_ENABLED:
        policies += ["ramp_rt", "two_bucket", "hetero_l2"]
    for pol in policies:
        out_c = out_sentinel.clone()
        hypergemm.fp8_grouped_gemm_nt_contiguous(
            aq, bq, a_s, b_s, m_zero, out=out_c, out_dtype=torch.float32, tile_policy=pol
        )
        assert torch.equal(out_c, out_sentinel)

    # Masked all-empty
    aq_m = torch.zeros((E, 32, K), device="cuda", dtype=torch.float8_e4m3fn)
    as_m = torch.zeros((E, 32, K // 128), device="cuda", dtype=torch.float32)
    mm_zero = torch.zeros((E,), dtype=torch.int32, device="cuda")
    out_m = torch.full((E, 32, N), 3.25, device="cuda", dtype=torch.float32)
    hypergemm.fp8_grouped_gemm_nt_masked(aq_m, bq, as_m, b_s, mm_zero, out=out_m, out_dtype=torch.float32)
    assert torch.equal(out_m, torch.full_like(out_m, 3.25))


@pytest.mark.parametrize("rmode,det", [
    ("fp32_det", True),
    ("fp32_atomic", False),
    ("bf16_atomic", False),
])
@pytest.mark.parametrize("zero_what", ["x_bf16", "x_fp8", "w1", "w2", "w1_scale", "w2_scale", "weights", "all_neg1"])
def test_fused_moe_zero_inputs(rmode, det, zero_what):
    T, E, k, H, I = 19, 8, 2, 256, 256
    w1, w1s, w2, w2s = _make_moe_weights(E, H, I, seed=2)
    torch.manual_seed(3)
    x = torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.5
    topk_ids = torch.randint(0, E, (T, k), device="cuda", dtype=torch.int32)
    topk_w = torch.softmax(torch.randn((T, k), device="cuda", dtype=torch.float32), dim=-1)
    a1s = None

    if zero_what == "x_bf16":
        x = torch.zeros_like(x)
    elif zero_what == "x_fp8":
        x = torch.zeros((T, H), device="cuda", dtype=torch.float8_e4m3fn)
        a1s = torch.zeros((T, H // 128), device="cuda", dtype=torch.float32)
    elif zero_what == "w1":
        w1 = torch.zeros_like(w1)
    elif zero_what == "w2":
        w2 = torch.zeros_like(w2)
    elif zero_what == "w1_scale":
        w1s = torch.zeros_like(w1s)
    elif zero_what == "w2_scale":
        w2s = torch.zeros_like(w2s)
    elif zero_what == "weights":
        topk_w = torch.zeros_like(topk_w)
    elif zero_what == "all_neg1":
        topk_ids = torch.full_like(topk_ids, -1)

    got = hypergemm.fused_moe_fp8(
        x, w1, w2, w1s, w2s, topk_ids, topk_w,
        a1_scale=a1s, deterministic=det, reduction_mode=rmode,
    )
    assert not torch.isnan(got).any() and not torch.isinf(got).any()
    assert torch.equal(got, torch.zeros_like(got))


def test_fused_moe_empty_t_and_e():
    E, k, H, I = 4, 2, 256, 256
    w1, w1s, w2, w2s = _make_moe_weights(E, H, I, seed=4)
    # T = 0, do_finalize=True & False
    x0 = torch.empty((0, H), device="cuda", dtype=torch.bfloat16)
    ids0 = torch.empty((0, k), device="cuda", dtype=torch.int32)
    wt0 = torch.empty((0, k), device="cuda", dtype=torch.float32)
    y0 = hypergemm.fused_moe_fp8(x0, w1, w2, w1s, w2s, ids0, wt0)
    assert y0.shape == (0, H)
    y0u, tmap0, moff0 = hypergemm.fused_moe_fp8(x0, w1, w2, w1s, w2s, ids0, wt0, do_finalize=False)
    assert y0u.shape == (0, H) and tmap0.shape == (0,) and torch.equal(moff0, torch.zeros((E + 1,), dtype=torch.int32, device="cuda"))

    # E_local = 0
    T = 8
    x = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros((T, k), device="cuda", dtype=torch.int32)
    wt = torch.ones((T, k), device="cuda", dtype=torch.float32)
    w1_e0 = torch.empty((0, 2 * I, H), device="cuda", dtype=torch.float8_e4m3fn)
    w2_e0 = torch.empty((0, H, I), device="cuda", dtype=torch.float8_e4m3fn)
    w1s_e0 = torch.empty((0, 2 * I // 128, H // 128), device="cuda", dtype=torch.float32)
    w2s_e0 = torch.empty((0, H // 128, I // 128), device="cuda", dtype=torch.float32)
    ye0 = hypergemm.fused_moe_fp8(x, w1_e0, w2_e0, w1s_e0, w2s_e0, ids, wt)
    assert ye0.shape == (T, H) and torch.equal(ye0, torch.zeros_like(ye0))


# ============================================================================
# 2. Extreme FP32 Scales
# ============================================================================

@pytest.mark.parametrize("sa_val,sb_val", [
    (1e18, 1e-18),   # Huge * tiny cancels to 1.0 (tests no intermediate overflow/underflow)
    (1e-18, 1e18),
    (1e8, 1e8),      # Large finite FP32 output (~1e16)
    (1e-18, 1e-18),  # Tiny finite FP32 output (~1e-36, near subnormal boundary)
    (1e-15, 1e-15),  # Very small normal FP32 (~1e-30)
])
def test_dense_extreme_scales(sa_val, sb_val):
    torch.manual_seed(11)
    M, N, K = 137, 256, 256
    aq, _ = quant_fp8_1x128(torch.randn((M, K), device="cuda", dtype=torch.bfloat16))
    bq, _ = quant_fp8_128x128(torch.randn((N, K), device="cuda", dtype=torch.bfloat16))
    a_s = torch.full((M, K // 128), sa_val, device="cuda", dtype=torch.float32)
    b_s = torch.full((N // 128, K // 128), sb_val, device="cuda", dtype=torch.float32)

    got = hypergemm.fp8_gemm_nt(aq, bq, a_s, b_s, out_dtype=torch.float32)
    ref = ref_fp8_gemm_fp64(aq, bq, a_s, b_s)
    assert not torch.isnan(got).any() and not torch.isinf(got).any()
    check_metrics(got, ref, rel_l2_max=5e-5, cos_min=0.999999)


def test_dense_mixed_dynamic_range_scales():
    torch.manual_seed(12)
    M, N, K = 128, 256, 512
    aq, _ = quant_fp8_1x128(torch.randn((M, K), device="cuda", dtype=torch.bfloat16))
    bq, _ = quant_fp8_128x128(torch.randn((N, K), device="cuda", dtype=torch.bfloat16))
    # Vary scales by 10 orders of magnitude across rows and K-blocks
    a_s = torch.ones((M, K // 128), device="cuda", dtype=torch.float32)
    a_s[:64, 0] = 1e-6
    a_s[:64, 1] = 1e4
    a_s[64:, :] = 1e-10
    b_s = torch.ones((N // 128, K // 128), device="cuda", dtype=torch.float32)
    b_s[0, :] = 1e-4
    b_s[1, :] = 1e4

    got = hypergemm.fp8_gemm_nt(aq, bq, a_s, b_s, out_dtype=torch.float32)
    ref = ref_fp8_gemm_fp64(aq, bq, a_s, b_s)
    check_metrics(got, ref, rel_l2_max=5e-5, cos_min=0.999999)


def test_grouped_extreme_scales_per_expert():
    torch.manual_seed(13)
    counts = [17, 64, 129, 32]
    E, N, K = len(counts), 256, 256
    M_tot = sum(counts)
    aq, _ = quant_fp8_1x128(torch.randn((M_tot, K), device="cuda", dtype=torch.bfloat16))
    bq, _ = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16))
    a_s = torch.ones((M_tot, K // 128), device="cuda", dtype=torch.float32)
    b_s = torch.ones((E, N // 128, K // 128), device="cuda", dtype=torch.float32)
    # Per-expert extreme scales
    pairs = [(1e-12, 1e12), (1e15, 1e-15), (1e-10, 1e-10), (0.0, 1e10)]
    cur = 0
    for e, (sa_v, sb_v) in enumerate(pairs):
        a_s[cur : cur + counts[e]] = sa_v
        b_s[e] = sb_v
        cur += counts[e]

    m_off = _make_offsets(counts)
    got = hypergemm.fp8_grouped_gemm_nt_contiguous(aq, bq, a_s, b_s, m_off, out_dtype=torch.float32)
    assert not torch.isnan(got).any() and not torch.isinf(got).any()
    cur = 0
    for e, c in enumerate(counts):
        ref = ref_fp8_gemm_fp64(aq[cur : cur + c], bq[e], a_s[cur : cur + c], b_s[e])
        if e == 3:
            assert torch.equal(got[cur : cur + c], torch.zeros_like(got[cur : cur + c]))
        else:
            check_metrics(got[cur : cur + c], ref, rel_l2_max=5e-5, cos_min=0.999999)
        cur += c


def test_fused_moe_extreme_scales_and_large_negative_gate():
    torch.manual_seed(14)
    T, E, k, H, I = 37, 4, 2, 256, 256
    x = torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.5
    w1, w1s, w2, w2s = _make_moe_weights(E, H, I, scale=0.08, seed=15)
    # Expert 0: huge w1s, tiny w2s (but keep gate/up finite so SwiGLU doesn't overflow BF16 output)
    # Expert 1: tiny w1s (1e-8), compensating w2s (1e8) -> tests dynamic FC1 quant rescaling!
    w1s[1] *= 1e-8
    w2s[1] *= 1e8
    # Expert 2: large positive/negative gate pre-activations (~+-40) testing expf(-gate) stability
    w1s[2] *= 50.0
    w2s[2] *= 1e-2

    topk_ids = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 2]] * 9 + [[1, 3]], dtype=torch.int32, device="cuda")
    topk_w = torch.full((T, k), 0.5, device="cuda", dtype=torch.float32)

    got = hypergemm.fused_moe_fp8(x, w1, w2, w1s, w2s, topk_ids, topk_w, deterministic=True)
    ref = ref_fused_moe_fp32(x, w1, w2, w1s, w2s, topk_ids, topk_w)
    assert not torch.isnan(got).any() and not torch.isinf(got).any()
    check_metrics(got, ref, rel_l2_max=5e-3, cos_min=0.9999)


# ============================================================================
# 3. a_scale_eps = 0.0 (Critical regression test for 0 * (448/0) = NaN)
# ============================================================================

@pytest.mark.parametrize("T,tile_policy", [
    (1, "static_16"),     # quant_and_route_small + Fc1Cfg16
    (19, "static_32"),    # quant_and_route_small + Fc1Cfg32
    (45, "static_64"),    # quant_and_route_small + Fc1Cfg64
    (135, "static_128"),  # quant_and_route_small + FC1-B (BM=128)
    (600, "auto"),        # quant_1x128_bf16_kernel + general multi-CTA route + FC1-B
])
@pytest.mark.parametrize("pattern", ["all_zero_x", "mixed_zero_rows", "zero_up_swiglu", "normal", "subnormal_x"])
def test_fused_moe_eps_zero(T, tile_policy, pattern):
    E, k, H, I = 4, 2, 256, 256
    w1, w1s, w2, w2s = _make_moe_weights(E, H, I, scale=0.08, seed=21)
    torch.manual_seed(22 + T)
    x = torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.5
    topk_ids = torch.randint(0, E, (T, k), device="cuda", dtype=torch.int32)
    topk_w = torch.softmax(torch.randn((T, k), device="cuda", dtype=torch.float32), dim=-1)

    if pattern == "all_zero_x":
        x.zero_()
    elif pattern == "mixed_zero_rows":
        x[::2].zero_()
        x[:, :128].zero_()  # half of 1x128 blocks zero even in non-zero rows
    elif pattern == "zero_up_swiglu":
        # Zero up-projection weights -> gate != 0, up == 0 -> SwiGLU == 0 -> FC1 quant sees amax==0!
        w1[:, I:, :].zero_()
    elif pattern == "subnormal_x":
        # Tiny positive BF16 (~1e-38) where amax > 0 and 448/amax > FLT_MAX (overflows to +inf!)
        x = torch.zeros((T, H), device="cuda", dtype=torch.bfloat16)
        x[:, 0] = torch.tensor(1e-38, device="cuda", dtype=torch.bfloat16)
        w1s = torch.full_like(w1s, 1.0)
        w2s = torch.full_like(w2s, 1.0)

    got = hypergemm.fused_moe_fp8(
        x, w1, w2, w1s, w2s, topk_ids, topk_w,
        a_scale_eps=0.0,
        deterministic=True,
        tile_policy=tile_policy,
    )
    assert not torch.isnan(got).any(), f"NaN detected with a_scale_eps=0.0 ({pattern}, T={T}, {tile_policy})"
    assert not torch.isinf(got).any(), f"Inf detected with a_scale_eps=0.0 ({pattern}, T={T}, {tile_policy})"

    if pattern in ("all_zero_x", "zero_up_swiglu"):
        assert torch.equal(got, torch.zeros_like(got))
    elif pattern in ("mixed_zero_rows", "normal") and T <= 135:
        ref = ref_fused_moe_fp32(x, w1, w2, w1s, w2s, topk_ids, topk_w, a_scale_eps=0.0)
        check_metrics(got, ref, rel_l2_max=5e-3, cos_min=0.9999)
        if pattern == "mixed_zero_rows":
            assert torch.equal(got[::2], torch.zeros_like(got[::2]))


# ============================================================================
# 4. Empty Experts & Boundary Counts
# ============================================================================

@pytest.mark.parametrize("active_e", [0, 63, 127])
def test_grouped_127_of_128_empty_experts(active_e):
    torch.manual_seed(30 + active_e)
    E, N, K = 128, 256, 256
    counts = [0] * E
    counts[active_e] = 73
    M_tot = sum(counts)
    aq, a_s = quant_fp8_1x128(torch.randn((M_tot, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16))
    m_off = _make_offsets(counts)
    ref = ref_fp8_gemm_fp64(aq, bq[active_e], a_s, b_s[active_e])

    policies = ["auto", "static_128", "static_64", "static_32", "static_16"]
    if ALL_SCHED_ENABLED:
        policies += ["ramp_rt", "two_bucket", "hetero_l2"]
    for pol in policies:
        got = hypergemm.fp8_grouped_gemm_nt_contiguous(
            aq, bq, a_s, b_s, m_off, out_dtype=torch.float32, tile_policy=pol
        )
        check_metrics(got, ref, rel_l2_max=5e-5, cos_min=0.999999)


def test_grouped_alternating_empty_and_tile_boundaries():
    torch.manual_seed(35)
    counts = [0, 1, 0, 15, 0, 16, 0, 17, 0, 31, 32, 33, 0, 63, 64, 65, 0, 127, 128, 129, 0]
    E, N, K = len(counts), 256, 256
    M_tot = sum(counts)
    aq, a_s = quant_fp8_1x128(torch.randn((M_tot, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16))
    m_off = _make_offsets(counts)

    policies = ["auto", "static_128", "static_64", "static_32", "static_16"]
    if ALL_SCHED_ENABLED:
        policies += ["ramp_rt", "two_bucket", "hetero_l2"]
    for pol in policies:
        got = hypergemm.fp8_grouped_gemm_nt_contiguous(
            aq, bq, a_s, b_s, m_off, out_dtype=torch.float32, tile_policy=pol
        )
        cur = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            ref = ref_fp8_gemm_fp64(aq[cur : cur + c], bq[e], a_s[cur : cur + c], b_s[e])
            check_metrics(got[cur : cur + c], ref, rel_l2_max=5e-5, cos_min=0.999999)
            cur += c


@pytest.mark.parametrize("rmode,det", [
    ("fp32_det", True),
    ("fp32_atomic", False),
    ("bf16_atomic", False),
])
def test_fused_moe_empty_experts_and_partial_ep_hits(rmode, det):
    # E_local=16 with local_expert_offset=32 -> tokens routed outside [32, 48) have 0 local experts.
    T, E_local, offset, k, H, I = 41, 16, 32, 4, 256, 256
    w1, w1s, w2, w2s = _make_moe_weights(E_local, H, I, scale=0.08, seed=40)
    torch.manual_seed(41)
    x = torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.5
    # Leave experts 0..13 empty, only local experts 14 and 15 active; half of tokens miss local range completely
    topk_ids = torch.full((T, k), 0, device="cuda", dtype=torch.int32)  # out of [32, 48)
    for t in range(0, T, 2):
        topk_ids[t, 0] = offset + 14
        if t % 4 == 0:
            topk_ids[t, 1] = offset + 15
    topk_w = torch.softmax(torch.randn((T, k), device="cuda", dtype=torch.float32), dim=-1)

    got = hypergemm.fused_moe_fp8(
        x, w1, w2, w1s, w2s, topk_ids, topk_w,
        local_expert_offset=offset,
        deterministic=det,
        reduction_mode=rmode,
    )
    ref = ref_fused_moe_fp32(
        x, w1, w2, w1s, w2s, topk_ids, topk_w,
        local_expert_offset=offset,
        bf16_seq_reduce=(rmode == "bf16_atomic"),
    )
    tol = 6e-3 if rmode == "bf16_atomic" else 5e-3
    check_metrics(got, ref, rel_l2_max=tol, cos_min=0.9999)
    # Odd tokens had zero local experts -> must be exact 0.0
    assert torch.equal(got[1::2], torch.zeros_like(got[1::2]))


# ============================================================================
# 5. Extreme Routing Skew
# ============================================================================

@pytest.mark.parametrize("rmode,det", [
    ("fp32_det", True),
    ("fp32_atomic", False),
    ("bf16_atomic", False),
])
@pytest.mark.parametrize("tile_policy", ["auto", "static_16", "static_64", "static_128"])
def test_fused_moe_extreme_single_expert_collapse(rmode, det, tile_policy):
    # 100% of tokens collapse onto 1 hot expert out of E=64 (63 empty experts)
    T, E, k, H, I = 140, 64, 1, 256, 256
    w1, w1s, w2, w2s = _make_moe_weights(E, H, I, scale=0.06, seed=50)
    torch.manual_seed(51)
    x = torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.5
    topk_ids = torch.full((T, k), 42, device="cuda", dtype=torch.int32)
    topk_w = torch.ones((T, k), device="cuda", dtype=torch.float32)

    got = hypergemm.fused_moe_fp8(
        x, w1, w2, w1s, w2s, topk_ids, topk_w,
        deterministic=det, reduction_mode=rmode, tile_policy=tile_policy,
    )
    ref = ref_fused_moe_fp32(x, w1, w2, w1s, w2s, topk_ids, topk_w)
    check_metrics(got, ref, rel_l2_max=5e-3, cos_min=0.9999)


@pytest.mark.parametrize("rmode,det", [
    ("fp32_det", True),
    ("fp32_atomic", False),
    ("bf16_atomic", False),
])
def test_fused_moe_extreme_zipf_and_duplicate_topk_skew(rmode, det):
    # Heavy Zipf alpha=2.0 with top_k=8 across E=64 (most experts empty, top few experts heavily loaded)
    T, E, k, H, I = 96, 64, 8, 256, 256
    w1, w1s, w2, w2s = _make_moe_weights(E, H, I, scale=0.06, seed=60)
    torch.manual_seed(61)
    x = torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.5
    probs = torch.tensor([1.0 / ((i + 1) ** 2.0) for i in range(E)], device="cuda")
    probs = probs / probs.sum()
    topk_ids = torch.multinomial(probs.expand(T, E), num_samples=k, replacement=False).to(torch.int32)
    topk_w = torch.softmax(torch.randn((T, k), device="cuda", dtype=torch.float32), dim=-1)

    got = hypergemm.fused_moe_fp8(
        x, w1, w2, w1s, w2s, topk_ids, topk_w,
        deterministic=det, reduction_mode=rmode,
    )
    ref = ref_fused_moe_fp32(
        x, w1, w2, w1s, w2s, topk_ids, topk_w,
        bf16_seq_reduce=(rmode == "bf16_atomic"),
    )
    tol = 6e-3 if rmode == "bf16_atomic" else 5e-3
    check_metrics(got, ref, rel_l2_max=tol, cos_min=0.9999)


def test_grouped_extreme_skew_zipf2_all_policies():
    torch.manual_seed(70)
    E, N, K = 64, 256, 256
    # 1 giant expert (513 rows), 2 medium (65, 33), 3 tiny (1, 3, 16), 58 empty
    counts = [0] * E
    counts[5] = 513
    counts[17] = 65
    counts[29] = 33
    counts[41] = 16
    counts[53] = 3
    counts[63] = 1
    M_tot = sum(counts)
    aq, a_s = quant_fp8_1x128(torch.randn((M_tot, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16))
    m_off = _make_offsets(counts)

    policies = ["auto", "static_128", "static_64", "static_32", "static_16"]
    if ALL_SCHED_ENABLED:
        policies += ["ramp_rt", "two_bucket", "hetero_l2"]
    for pol in policies:
        got = hypergemm.fp8_grouped_gemm_nt_contiguous(
            aq, bq, a_s, b_s, m_off, out_dtype=torch.float32, tile_policy=pol
        )
        cur = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            ref = ref_fp8_gemm_fp64(aq[cur : cur + c], bq[e], a_s[cur : cur + c], b_s[e])
            check_metrics(got[cur : cur + c], ref, rel_l2_max=5e-5, cos_min=0.999999)
            cur += c
