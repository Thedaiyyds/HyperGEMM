"""M2 Ragged contiguous & masked grouped FP8 NT GEMM tests (Spec §5.1 #2-#3, Review Focus #2-#5)."""
import pytest
import torch

import hypergemm
from tests.ref import check_metrics, quant_fp8_128x128, quant_fp8_1x128, ref_fp8_gemm_fp64


def _bit_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.view(torch.uint32) != b.view(torch.uint32)).sum().item())


def _make_offsets(counts, device="cuda"):
    off = [0]
    for c in counts:
        off.append(off[-1] + c)
    return torch.tensor(off, dtype=torch.int32, device=device)


@pytest.mark.parametrize("policy", ["auto", "static_128", "static_64", "static_32", "static_16"])
def test_grouped_contiguous_ragged_0ulp(policy):
    torch.manual_seed(11)
    counts = [0, 1, 7, 16, 0, 63, 64, 65, 127, 128, 129, 264, 721]
    E = len(counts)
    M_act = sum(counts)
    M_cap = M_act + 100  # CUDA Graph fixed-cap tail
    N, K = 256, 256
    aq, a_s = quant_fp8_1x128(torch.randn((M_cap, K), device="cuda", dtype=torch.bfloat16) * 0.7)
    bq, b_s = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.05)
    m_off = _make_offsets(counts)

    got = hypergemm.fp8_grouped_gemm_nt_contiguous(
        aq, bq, a_s, b_s, m_off, out_dtype=torch.float32, tile_policy=policy
    )
    assert got.shape == (M_cap, N) and got.dtype == torch.float32

    cur = 0
    for e, c in enumerate(counts):
        if c == 0:
            continue
        ref_e = hypergemm.fp8_gemm_nt_legacy_ref(aq[cur : cur + c], bq[e], a_s[cur : cur + c], b_s[e])
        assert _bit_diff(got[cur : cur + c], ref_e) == 0, f"policy={policy} e={e} c={c}"
        cur += c


def test_grouped_contiguous_all_zero_experts():
    E, M_cap, N, K = 8, 64, 128, 128
    aq = torch.zeros((M_cap, K), device="cuda", dtype=torch.float8_e4m3fn)
    bq = torch.zeros((E, N, K), device="cuda", dtype=torch.float8_e4m3fn)
    a_s = torch.ones((M_cap, 1), device="cuda", dtype=torch.float32)
    b_s = torch.ones((E, 1, 1), device="cuda", dtype=torch.float32)
    m_off = torch.zeros((E + 1,), dtype=torch.int32, device="cuda")
    out = torch.full((M_cap, N), 42.0, device="cuda", dtype=torch.bfloat16)
    hypergemm.fp8_grouped_gemm_nt_contiguous(aq, bq, a_s, b_s, m_off, out=out)
    assert torch.all(out == 42.0)


def test_grouped_cross_expert_nan_isolation():
    """Expert e (m=17) tail reads into expert e+1 row 0 holding NaN; e's output must stay NaN-free."""
    torch.manual_seed(22)
    counts = [17, 5, 130]
    E, N, K = 3, 256, 256
    M_cap = sum(counts) + 16
    aq, a_s = quant_fp8_1x128(torch.randn((M_cap, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.1)
    aq_u = aq.view(torch.uint8).clone()
    aq_u[17, :] = 0x7F  # NaN at expert 1 row 0
    a_s_bad = a_s.clone()
    a_s_bad[17, :] = float("nan")
    m_off = _make_offsets(counts)

    got = hypergemm.fp8_grouped_gemm_nt_contiguous(
        aq_u.view(torch.float8_e4m3fn), bq, a_s_bad, b_s, m_off, out_dtype=torch.float32, tile_policy="static_128"
    )
    assert not torch.isnan(got[:17]).any(), "NaN leaked from expert 1 into expert 0!"
    assert torch.isnan(got[17]).all()
    assert not torch.isnan(got[22:152]).any()


def test_grouped_scale_layouts_and_bf16():
    torch.manual_seed(33)
    counts = [19, 0, 145]
    E, M_cap, N, K = 3, 200, 256, 256
    aq, as_mk = quant_fp8_1x128(torch.randn((M_cap, K), device="cuda", dtype=torch.bfloat16))
    bq, bs_nk = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.05)
    as_km = as_mk.t().contiguous()
    bs_kn = bs_nk.transpose(1, 2).contiguous()
    M_pad = 256
    buf = torch.full((K // 128, M_pad), -77.0, device="cuda", dtype=torch.float32)
    buf[:, :M_cap] = as_km
    as_col = buf[:, :M_cap].t()
    m_off = _make_offsets(counts)

    for sa, alay, sb, blay in [
        (as_mk, "MK", bs_nk, "NK"),
        (as_km, "KM", bs_nk, "NK"),
        (as_col, "auto", bs_kn, "KN"),
    ]:
        got = hypergemm.fp8_grouped_gemm_nt_contiguous(
            aq, bq, sa, sb, m_off, a_scale_layout=alay, b_scale_layout=blay, out_dtype=torch.bfloat16
        )
        cur = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            ref = ref_fp8_gemm_fp64(aq[cur : cur + c], bq[e], as_mk[cur : cur + c], bs_nk[e], "MK", "NK")
            check_metrics(got[cur : cur + c], ref, rel_l2_max=3e-3, cos_min=0.99999)
            cur += c


def test_grouped_masked_accuracy():
    torch.manual_seed(44)
    E, max_M, N, K = 6, 160, 256, 256
    masked = [0, 1, 16, 65, 128, 160]
    aq_flat, as_flat = quant_fp8_1x128(torch.randn((E * max_M, K), device="cuda", dtype=torch.bfloat16))
    aq = aq_flat.view(E, max_M, K).contiguous()
    a_s = as_flat.view(E, max_M, K // 128).contiguous()
    bq, b_s = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.05)
    mm = torch.tensor(masked, dtype=torch.int32, device="cuda")

    got = hypergemm.fp8_grouped_gemm_nt_masked(aq, bq, a_s, b_s, mm, out_dtype=torch.float32)
    assert got.shape == (E, max_M, N)
    for e, c in enumerate(masked):
        if c == 0:
            continue
        ref = hypergemm.fp8_gemm_nt_legacy_ref(aq[e, :c], bq[e], a_s[e, :c], b_s[e])
        assert _bit_diff(got[e, :c], ref) == 0, f"masked e={e} c={c}"


def test_grouped_cudagraph_mutated_metadata():
    torch.manual_seed(55)
    E, M_cap, max_M, N, K = 4, 256, 128, 128, 256
    aq, a_s = quant_fp8_1x128(torch.randn((M_cap, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.05)
    m_off = _make_offsets([32, 0, 64, 16])
    out = torch.empty((M_cap, N), device="cuda", dtype=torch.float32)
    ws = torch.empty((hypergemm.grouped_gemm_workspace_bytes(E, M_cap, N, K),), dtype=torch.uint8, device="cuda")

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        hypergemm.fp8_grouped_gemm_nt_contiguous(aq, bq, a_s, b_s, m_off, out_dtype=torch.float32, out=out, workspace=ws)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        hypergemm.fp8_grouped_gemm_nt_contiguous(aq, bq, a_s, b_s, m_off, out_dtype=torch.float32, out=out, workspace=ws)

    # Replay 1: all-zero
    out.fill_(123.0)
    m_off.copy_(_make_offsets([0, 0, 0, 0]))
    g.replay()
    assert torch.all(out == 123.0)

    # Replay 2: different skewed split
    new_c = [0, 131, 17, 108]
    m_off.copy_(_make_offsets(new_c))
    g.replay()
    cur = 0
    for e, c in enumerate(new_c):
        if c > 0:
            ref = hypergemm.fp8_gemm_nt_legacy_ref(aq[cur : cur + c], bq[e], a_s[cur : cur + c], b_s[e])
            assert _bit_diff(out[cur : cur + c], ref) == 0
            cur += c


def test_grouped_masked_cudagraph_and_clamp_and_schema():
    from torch._subclasses.fake_tensor import FakeTensorMode
    torch.manual_seed(66)
    E, max_M, N, K = 4, 128, 256, 256
    aq_f, as_f = quant_fp8_1x128(torch.randn((E * max_M, K), device="cuda", dtype=torch.bfloat16))
    aq = aq_f.view(E, max_M, K).contiguous()
    a_s = as_f.view(E, max_M, K // 128).contiguous()
    bq, b_s = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.05)
    mm = torch.tensor([16, 0, 65, 128], dtype=torch.int32, device="cuda")
    out = torch.empty((E, max_M, N), device="cuda", dtype=torch.float32)

    assert not torch.ops.hypergemm.fp8_grouped_gemm_nt_masked.default._schema.is_mutable
    assert torch.ops.hypergemm.fp8_grouped_gemm_nt_masked_out.default._schema.is_mutable
    assert torch.ops.hypergemm.fp8_grouped_gemm_nt_contiguous_out.default._schema.is_mutable
    with FakeTensorMode() as fm:
        fa, fb, fsa, fsb, fmm, fo = [fm.from_tensor(t) for t in (aq, bq, a_s, b_s, mm, out)]
        assert hypergemm.fp8_grouped_gemm_nt_masked(fa, fb, fsa, fsb, fmm).shape == (E, max_M, N)
        assert hypergemm.fp8_grouped_gemm_nt_masked(fa, fb, fsa, fsb, fmm, out_dtype=torch.float32, out=fo) is fo

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        hypergemm.fp8_grouped_gemm_nt_masked(aq, bq, a_s, b_s, mm, out_dtype=torch.float32, out=out)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        hypergemm.fp8_grouped_gemm_nt_masked(aq, bq, a_s, b_s, mm, out_dtype=torch.float32, out=out)

    out.fill_(88.0)
    mm.copy_(torch.tensor([0, 0, 0, 0], dtype=torch.int32, device="cuda"))
    g.replay()
    assert torch.all(out == 88.0)

    out.fill_(88.0)
    mm.copy_(torch.tensor([999, 0, 3, -5], dtype=torch.int32, device="cuda"))
    g.replay()
    ref0 = hypergemm.fp8_gemm_nt_legacy_ref(aq[0], bq[0], a_s[0], b_s[0])
    assert _bit_diff(out[0], ref0) == 0
    assert torch.all(out[1] == 88.0), "masked_m > max_M overwrote expert 1!"
    ref2 = hypergemm.fp8_gemm_nt_legacy_ref(aq[2, :3], bq[2], a_s[2, :3], b_s[2])
    assert _bit_diff(out[2, :3], ref2) == 0
    assert torch.all(out[2, 3:] == 88.0)
    assert torch.all(out[3] == 88.0)

    aq1 = aq[:, :1, :].contiguous()
    as1_km = torch.ones((E, K // 128, 1), device="cuda", dtype=torch.float32).transpose(1, 2)
    mm1 = torch.ones((E,), dtype=torch.int32, device="cuda")
    got1 = hypergemm.fp8_grouped_gemm_nt_masked(aq1, bq, as1_km, b_s, mm1, a_scale_layout="KM", out_dtype=torch.bfloat16)
    assert got1.shape == (E, 1, N)

    bad_as = a_s[:1].expand(E, max_M, K // 128)
    with pytest.raises(RuntimeError):
        hypergemm.fp8_grouped_gemm_nt_masked(aq, bq, bad_as, b_s, mm)
