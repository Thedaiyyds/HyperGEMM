"""M1 Dense FP8 block-scale NT GEMM tests (Spec §4.3, §5.1 #1, Review Focus #1 & #3)."""
import pytest
import torch

import hypergemm
from tests.ref import (
    FP8_MAX,
    check_metrics,
    quant_fp8_128x128,
    quant_fp8_1x128,
    ref_fp8_gemm_fp64,
)


def _bit_diff_count(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.view(torch.uint32) != b.view(torch.uint32)).sum().item())


@pytest.mark.parametrize("M", [1, 7, 16, 17, 64, 128, 129, 257])
@pytest.mark.parametrize("N,K", [(128, 128), (256, 256), (128, 512), (256, 128)])
def test_dense_0ulp_vs_legacy_qmma(M, N, K):
    torch.manual_seed(M * 1009 + N * 37 + K)
    a_bf = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.8
    b_bf = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    aq, a_s = quant_fp8_1x128(a_bf)
    bq, b_s = quant_fp8_128x128(b_bf)
    got = hypergemm.fp8_gemm_nt(aq, bq, a_s, b_s, out_dtype=torch.float32)
    ref_leg = hypergemm.fp8_gemm_nt_legacy_ref(aq, bq, a_s, b_s)
    assert got.shape == (M, N) and got.dtype == torch.float32
    assert _bit_diff_count(got, ref_leg) == 0, (
        f"max_abs={(got - ref_leg).abs().max().item():.3e} on ({M},{N},{K})"
    )


@pytest.mark.parametrize("variant", [0, 1, 2, 3, 4, 5])
def test_dense_all_variants_match_legacy(variant):
    torch.manual_seed(42 + variant)
    M, N, K = 257, 256, 512
    aq, a_s = quant_fp8_1x128(torch.randn((M, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05)
    got = torch.ops.hypergemm.fp8_gemm_nt(aq, bq, a_s, b_s, "auto", "NK", torch.float32, variant)
    ref_leg = hypergemm.fp8_gemm_nt_legacy_ref(aq, bq, a_s, b_s)
    assert _bit_diff_count(got, ref_leg) == 0, (
        f"variant={variant} max_abs={(got - ref_leg).abs().max().item():.3e}"
    )


@pytest.mark.parametrize("dist", ["gauss", "outlier_50x", "subnormal", "near_max"])
def test_dense_distributions_vs_fp64(dist):
    torch.manual_seed(7)
    M, N, K = 131, 256, 256
    if dist == "gauss":
        aq, a_s = quant_fp8_1x128(torch.randn((M, K), device="cuda", dtype=torch.bfloat16))
        bq, b_s = quant_fp8_128x128(torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05)
    elif dist == "outlier_50x":
        x = torch.randn((M, K), device="cuda", dtype=torch.float32) * 0.3
        mask = torch.rand_like(x) < 0.01
        x[mask] *= 50.0
        aq, a_s = quant_fp8_1x128(x)
        bq, b_s = quant_fp8_128x128(torch.randn((N, K), device="cuda", dtype=torch.float32) * 0.02)
    elif dist == "subnormal":
        bits_a = (torch.randint(0, 2, (M, K), device="cuda", dtype=torch.uint8) << 7) | torch.randint(1, 8, (M, K), device="cuda", dtype=torch.uint8)
        bits_b = (torch.randint(0, 2, (N, K), device="cuda", dtype=torch.uint8) << 7) | torch.randint(1, 8, (N, K), device="cuda", dtype=torch.uint8)
        aq = bits_a.view(torch.float8_e4m3fn)
        bq = bits_b.view(torch.float8_e4m3fn)
        a_s = torch.ones((M, K // 128), device="cuda", dtype=torch.float32)
        b_s = torch.ones((N // 128, K // 128), device="cuda", dtype=torch.float32)
    else:  # near_max +/-448
        bits_a = (torch.randint(0, 2, (M, K), device="cuda", dtype=torch.uint8) << 7) | 0x7E
        bits_b = (torch.randint(0, 2, (N, K), device="cuda", dtype=torch.uint8) << 7) | 0x7E
        aq = bits_a.view(torch.float8_e4m3fn)
        bq = bits_b.view(torch.float8_e4m3fn)
        a_s = torch.ones((M, K // 128), device="cuda", dtype=torch.float32) * 0.25
        b_s = torch.ones((N // 128, K // 128), device="cuda", dtype=torch.float32) * 0.25

    ref = ref_fp8_gemm_fp64(aq, bq, a_s, b_s, "MK", "NK")
    got_f32 = hypergemm.fp8_gemm_nt(aq, bq, a_s, b_s, out_dtype=torch.float32)
    check_metrics(got_f32, ref, rel_l2_max=1e-5, cos_min=0.999999)
    got_bf16 = hypergemm.fp8_gemm_nt(aq, bq, a_s, b_s, out_dtype=torch.bfloat16)
    check_metrics(got_bf16, ref, rel_l2_max=3e-3, cos_min=0.99999)


def test_dense_scale_layouts_and_square_ambiguity():
    torch.manual_seed(99)
    # 1. Square a_scale: M=16, K=2048 -> kb=16 == M
    M, N, K = 16, 256, 2048
    aq, a_s_mk = quant_fp8_1x128(torch.randn((M, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s_nk = quant_fp8_128x128(torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05)
    # Make a_s_mk strongly asymmetric so transposing changes result dramatically
    a_s_mk = a_s_mk * torch.linspace(0.5, 4.0, 16, device="cuda").unsqueeze(0)
    a_s_km = a_s_mk.t().contiguous()
    # Strided col-major [M, kb] with stride (1, M_pad)
    M_pad = 32
    buf = torch.full((16, M_pad), -999.0, device="cuda", dtype=torch.float32)
    buf[:, :M] = a_s_km
    a_s_col = buf[:, :M].t()  # shape [16, 16], stride (1, 32)
    assert a_s_col.shape == (16, 16) and a_s_col.stride() == (1, 32)

    ref = ref_fp8_gemm_fp64(aq, bq, a_s_mk, b_s_nk, "MK", "NK")
    for sa, lay in [(a_s_mk, "MK"), (a_s_km, "KM"), (a_s_col, "auto"), (a_s_col, "KM")]:
        got = hypergemm.fp8_gemm_nt(aq, bq, sa, b_s_nk, a_scale_layout=lay, b_scale_layout="NK", out_dtype=torch.float32)
        check_metrics(got, ref, rel_l2_max=1e-5, cos_min=0.999999)

    # 2. Square b_scale: N=K=512 -> 4x4
    M, N, K = 32, 512, 512
    aq, a_s = quant_fp8_1x128(torch.randn((M, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s_nk = quant_fp8_128x128(torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05)
    b_s_nk = b_s_nk * torch.tensor([[1.0, 2.0, 3.0, 4.0]], device="cuda")
    b_s_kn = b_s_nk.t().contiguous()
    ref2 = ref_fp8_gemm_fp64(aq, bq, a_s, b_s_nk, "MK", "NK")
    g_nk = hypergemm.fp8_gemm_nt(aq, bq, a_s, b_s_nk, b_scale_layout="NK", out_dtype=torch.float32)
    g_kn = hypergemm.fp8_gemm_nt(aq, bq, a_s, b_s_kn, b_scale_layout="KN", out_dtype=torch.float32)
    check_metrics(g_nk, ref2, rel_l2_max=1e-5, cos_min=0.999999)
    check_metrics(g_kn, ref2, rel_l2_max=1e-5, cos_min=0.999999)


def test_dense_edge_cases_and_oob_canary():
    # M = 0
    aq0 = torch.empty((0, 128), device="cuda", dtype=torch.float8_e4m3fn)
    bq0 = torch.empty((128, 128), device="cuda", dtype=torch.float8_e4m3fn)
    as0 = torch.empty((0, 1), device="cuda", dtype=torch.float32)
    bs0 = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    out0 = hypergemm.fp8_gemm_nt(aq0, bq0, as0, bs0)
    assert out0.shape == (0, 128) and out0.dtype == torch.bfloat16

    # Alignment errors
    for bad_n, bad_k in [(192, 128), (128, 192)]:
        a = torch.zeros((16, bad_k), device="cuda", dtype=torch.float8_e4m3fn)
        b = torch.zeros((bad_n, bad_k), device="cuda", dtype=torch.float8_e4m3fn)
        sa = torch.ones((16, max(1, bad_k // 128)), device="cuda", dtype=torch.float32)
        sb = torch.ones((max(1, bad_n // 128), max(1, bad_k // 128)), device="cuda", dtype=torch.float32)
        with pytest.raises(RuntimeError):
            hypergemm.fp8_gemm_nt(a, b, sa, sb)

    # OOB canary on padded out buffer
    M, N, K = 129, 256, 128
    aq, a_s = quant_fp8_1x128(torch.randn((M, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1)
    canary = torch.full((M + 32, N), 777.0, device="cuda", dtype=torch.bfloat16)
    hypergemm.fp8_gemm_nt(aq, bq, a_s, b_s, out=canary[:M])
    assert torch.all(canary[M:] == 777.0), "OOB write past M detected!"


def test_dense_nan_propagation():
    M, N, K = 32, 128, 256
    aq, a_s = quant_fp8_1x128(torch.randn((M, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1)
    aq_u = aq.view(torch.uint8).clone()
    aq_u[5, 130] = 0x7F  # E4M3 NaN
    got = hypergemm.fp8_gemm_nt(aq_u.view(torch.float8_e4m3fn), bq, a_s, b_s, out_dtype=torch.float32)
    assert torch.isnan(got[5]).all()
    assert not torch.isnan(got[:5]).any() and not torch.isnan(got[6:]).any()


def test_dense_large_shape_bf16():
    torch.manual_seed(123)
    M, N, K = 1024, 1024, 2048
    aq, a_s = quant_fp8_1x128(torch.randn((M, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05)
    got = hypergemm.fp8_gemm_nt(aq, bq, a_s, b_s, out_dtype=torch.bfloat16)
    ref = ref_fp8_gemm_fp64(aq, bq, a_s, b_s, "MK", "NK")
    check_metrics(got, ref, rel_l2_max=3e-3, cos_min=0.99999)


def test_dense_m1_km_alignment_nan_and_cudagraph():
    import os
    from torch.utils._python_dispatch import TorchDispatchMode

    # M=1 and K=128 degenerate KM layout disambiguation
    for M, K in [(1, 256), (17, 128)]:
        aq, as_mk = quant_fp8_1x128(torch.randn((M, K), device="cuda", dtype=torch.bfloat16))
        bq, bs = quant_fp8_128x128(torch.randn((128, K), device="cuda", dtype=torch.bfloat16) * 0.1)
        as_col = as_mk.t().contiguous().t()
        ref = ref_fp8_gemm_fp64(aq, bq, as_mk, bs, "MK", "NK")
        got = hypergemm.fp8_gemm_nt(aq, bq, as_col, bs, a_scale_layout="KM", out_dtype=torch.float32)
        check_metrics(got, ref, rel_l2_max=1e-5, cos_min=0.999999)

    # M=0 still validates a_scale shape/dtype
    aq0 = torch.empty((0, 128), device="cuda", dtype=torch.float8_e4m3fn)
    bq0, bs0 = quant_fp8_128x128(torch.randn((128, 128), device="cuda", dtype=torch.bfloat16) * 0.1)
    with pytest.raises(RuntimeError):
        hypergemm.fp8_gemm_nt(aq0, bq0, torch.empty((0, 2), device="cuda", dtype=torch.float32), bs0)

    # Misaligned out view rejected
    buf = torch.empty((16 * 128 + 1,), device="cuda", dtype=torch.bfloat16)
    bad_out = buf[1:].view(16, 128)
    aq, a_s = quant_fp8_1x128(torch.randn((16, 128), device="cuda", dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="aligned"):
        hypergemm.fp8_gemm_nt(aq, bq0, a_s, bs0, out=bad_out)

    # 0xFF NaN, scale NaN, and BF16 NaN propagation
    aq_u = aq.view(torch.uint8).clone()
    aq_u[3, 7] = 0xFF
    a_s_bad = a_s.clone()
    a_s_bad[9, 0] = float("nan")
    got_bf = hypergemm.fp8_gemm_nt(aq_u.view(torch.float8_e4m3fn), bq0, a_s_bad, bs0, out_dtype=torch.bfloat16)
    assert torch.isnan(got_bf[3]).all() and torch.isnan(got_bf[9]).all()

    # Verify TORCH_LIBRARY schema mutability & FakeTensor execution (SchemaCheckMode lacks FP8 mul_cuda in torch 2.15)
    from torch._subclasses.fake_tensor import FakeTensorMode
    assert not torch.ops.hypergemm.fp8_gemm_nt.default._schema.is_mutable
    assert torch.ops.hypergemm.fp8_gemm_nt_out.default._schema.is_mutable
    out = torch.empty((16, 128), device="cuda", dtype=torch.bfloat16)
    with FakeTensorMode() as fm:
        fa, fb, fsa, fsb, fo = [fm.from_tensor(t) for t in (aq, bq0, a_s, bs0, out)]
        assert hypergemm.fp8_gemm_nt(fa, fb, fsa, fsb).shape == (16, 128)
        assert hypergemm.fp8_gemm_nt(fa, fb, fsa, fsb, out=fo) is fo

    # CUDA Graph capture/replay
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        hypergemm.fp8_gemm_nt(aq, bq0, a_s, bs0, out=out)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        hypergemm.fp8_gemm_nt(aq, bq0, a_s, bs0, out=out)
    out.fill_(99.0)
    g.replay()
    ref_cg = ref_fp8_gemm_fp64(aq, bq0, a_s, bs0, "MK", "NK")
    check_metrics(out, ref_cg, rel_l2_max=3e-3, cos_min=0.99999)


def test_dense_real_qwen3_30b_fp8_weight_slice():
    import os
    slice_path = os.environ.get("HYPERGEMM_QWEN3_SLICE", "")
    if not slice_path or not os.path.exists(slice_path):
        pytest.skip("Set HYPERGEMM_QWEN3_SLICE to run real Qwen3-30B-A3B-FP8 weight slice test")
    d = torch.load(slice_path, map_location="cuda", weights_only=True)
    w = d["model.layers.0.mlp.experts.0.gate_proj.weight"].view(torch.float8_e4m3fn).contiguous()
    ws = d["model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"].contiguous()
    torch.manual_seed(777)
    aq, a_s = quant_fp8_1x128(torch.randn((193, w.size(1)), device="cuda", dtype=torch.bfloat16))
    got_f32 = hypergemm.fp8_gemm_nt(aq, w, a_s, ws, out_dtype=torch.float32)
    ref_leg = hypergemm.fp8_gemm_nt_legacy_ref(aq, w, a_s, ws)
    assert _bit_diff_count(got_f32, ref_leg) == 0
    ref_64 = ref_fp8_gemm_fp64(aq, w, a_s, ws, "MK", "NK")
    check_metrics(got_f32, ref_64, rel_l2_max=1e-5, cos_min=0.999999)
    got_bf16 = hypergemm.fp8_gemm_nt(aq, w, a_s, ws, out_dtype=torch.bfloat16)
    check_metrics(got_bf16, ref_64, rel_l2_max=3e-3, cos_min=0.99999)
