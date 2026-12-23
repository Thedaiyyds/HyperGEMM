"""M3 Routing-aware scheduler tests (S0/S1/S2/S3, Gate G3 contract)."""
import os
import pytest
import torch

import hypergemm
from benchmarks.common import make_routing_counts
from tests.ref import check_metrics, quant_fp8_128x128, quant_fp8_1x128, ref_fp8_gemm_fp64

ALL_SCHED_ENABLED = os.environ.get("HYPERGEMM_EXPECT_ALL_SCHEDULERS", "1") == "1"
DYN_POLICIES = ["ramp_rt", "two_bucket", "hetero_l2"]


def _bit_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.view(torch.uint32) != b.view(torch.uint32)).sum().item())


def _make_offsets(counts, device="cuda"):
    off = [0]
    for c in counts:
        off.append(off[-1] + c)
    return torch.tensor(off, dtype=torch.int32, device=device)


@pytest.mark.parametrize("policy", DYN_POLICIES)
@pytest.mark.parametrize(
    "name,E,T,k,dist",
    [
        ("uniform", 8, 256, 2, "uniform"),
        ("zipf10", 16, 256, 4, "zipf_1.0"),
        ("zipf13", 16, 256, 4, "zipf_1.3"),
        ("topk_only", 16, 128, 2, "topk_only"),
        ("ragged_mix", 12, 0, 0, "custom"),
        ("single_tok_experts", 10, 0, 0, "ones"),
        ("e256_sparse", 256, 64, 4, "zipf_1.0"),
    ],
)
def test_scheduler_0ulp_vs_s0(policy, name, E, T, k, dist):
    if not ALL_SCHED_ENABLED:
        pytest.skip("Built with HYPERGEMM_ENABLE_ALL_SCHEDULERS=OFF")
    torch.manual_seed(101)
    if dist == "custom":
        # Deliberately unsorted with 0, 1, 16, 17, 32, 33, 64, 65, 128, 129, 161, 300
        counts = [17, 0, 300, 1, 64, 129, 0, 33, 16, 161, 32, 65]
    elif dist == "ones":
        counts = [1, 0, 1, 1, 0, 0, 1, 2, 0, 1]
    else:
        counts = make_routing_counts(E, T, k, dist)
        # Rotate so heaviest expert is NOT index 0 (exercises heaviest-first sorting)
        counts = counts[3:] + counts[:3]

    M_act = sum(counts)
    M_cap = M_act + 73
    N, K = 256, 256
    aq, a_s = quant_fp8_1x128(torch.randn((M_cap, K), device="cuda", dtype=torch.bfloat16) * 0.7)
    bq, b_s = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.05)
    m_off = _make_offsets(counts)
    ws = torch.empty((hypergemm.grouped_gemm_workspace_bytes(E, M_cap, N, K),), dtype=torch.uint8, device="cuda")

    ref = hypergemm.fp8_grouped_gemm_nt_contiguous(
        aq, bq, a_s, b_s, m_off, out_dtype=torch.float32, tile_policy="static_128"
    )
    got = torch.full((M_cap, N), -999.0, device="cuda", dtype=torch.float32)
    hypergemm.fp8_grouped_gemm_nt_contiguous(
        aq, bq, a_s, b_s, m_off, out_dtype=torch.float32, out=got, workspace=ws, tile_policy=policy
    )
    assert _bit_diff(got[:M_act], ref[:M_act]) == 0, f"{policy} {name} bit mismatch"
    assert torch.all(got[M_act:] == -999.0), f"{policy} {name} wrote past M_act"


@pytest.mark.parametrize("policy", DYN_POLICIES)
def test_scheduler_all_zero_and_cudagraph_replay(policy):
    if not ALL_SCHED_ENABLED:
        pytest.skip("Built with HYPERGEMM_ENABLE_ALL_SCHEDULERS=OFF")
    torch.manual_seed(202)
    E, M_cap, N, K = 16, 1024, 256, 256
    aq, a_s = quant_fp8_1x128(torch.randn((M_cap, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.05)
    m_off = _make_offsets([0] * E)
    out = torch.full((M_cap, N), 7.5, device="cuda", dtype=torch.float32)
    ws = torch.empty((hypergemm.grouped_gemm_workspace_bytes(E, M_cap, N, K),), dtype=torch.uint8, device="cuda")

    # Eager all-zero
    hypergemm.fp8_grouped_gemm_nt_contiguous(
        aq, bq, a_s, b_s, m_off, out_dtype=torch.float32, out=out, workspace=ws, tile_policy=policy
    )
    assert torch.all(out == 7.5)

    # Capture with non-empty counts
    init_c = [15, 0, 140, 0, 64, 32, 0, 193, 1, 0, 0, 0, 128, 7, 33, 65]
    m_off.copy_(_make_offsets(init_c))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        hypergemm.fp8_grouped_gemm_nt_contiguous(
            aq, bq, a_s, b_s, m_off, out_dtype=torch.float32, out=out, workspace=ws, tile_policy=policy
        )
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        hypergemm.fp8_grouped_gemm_nt_contiguous(
            aq, bq, a_s, b_s, m_off, out_dtype=torch.float32, out=out, workspace=ws, tile_policy=policy
        )

    for new_c in [
        [0] * E,
        [2, 0, 0, 500, 0, 129, 64, 31, 0, 0, 17, 1, 0, 0, 0, 0],
        [64] * E,
        [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    ]:
        out.fill_(55.0)
        m_off.copy_(_make_offsets(new_c))
        g.replay()
        m_act = sum(new_c)
        if m_act > 0:
            ref = hypergemm.fp8_grouped_gemm_nt_contiguous(
                aq, bq, a_s, b_s, m_off, out_dtype=torch.float32, tile_policy="static_128"
            )
            assert _bit_diff(out[:m_act], ref[:m_act]) == 0, f"{policy} CG replay mismatch for {new_c[:5]}"
        assert torch.all(out[m_act:] == 55.0)


@pytest.mark.parametrize("policy", DYN_POLICIES)
def test_scheduler_bf16_auto_workspace_and_nan_isolation(policy):
    if not ALL_SCHED_ENABLED:
        pytest.skip("Built with HYPERGEMM_ENABLE_ALL_SCHEDULERS=OFF")
    torch.manual_seed(303)
    counts = [19, 130, 5, 65]
    E, M_cap, N, K = len(counts), sum(counts) + 12, 256, 256
    aq, a_s = quant_fp8_1x128(torch.randn((M_cap, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.05)
    aq_u = aq.view(torch.uint8).clone()
    aq_u[19, :] = 0x7F
    a_s_bad = a_s.clone()
    a_s_bad[19, :] = float("nan")
    m_off = _make_offsets(counts)

    # Also exercises workspace=None (PyTorch CUDACachingAllocator path)
    got = hypergemm.fp8_grouped_gemm_nt_contiguous(
        aq_u.view(torch.float8_e4m3fn), bq, a_s_bad, b_s, m_off, out_dtype=torch.bfloat16, tile_policy=policy
    )
    assert not torch.isnan(got[:19]).any()
    assert torch.isnan(got[19]).all()
    assert not torch.isnan(got[149:sum(counts)]).any()
    ref0 = ref_fp8_gemm_fp64(aq[:19], bq[0], a_s[:19], b_s[0], "MK", "NK")
    check_metrics(got[:19], ref0, rel_l2_max=3e-3, cos_min=0.99999)


def test_disabled_policy_rejected_when_off():
    if ALL_SCHED_ENABLED:
        pytest.skip("Only checked when HYPERGEMM_ENABLE_ALL_SCHEDULERS=OFF")
    E, M_cap, N, K = 4, 64, 128, 128
    aq = torch.zeros((M_cap, K), device="cuda", dtype=torch.float8_e4m3fn)
    bq = torch.zeros((E, N, K), device="cuda", dtype=torch.float8_e4m3fn)
    a_s = torch.ones((M_cap, 1), device="cuda", dtype=torch.float32)
    b_s = torch.ones((E, 1, 1), device="cuda", dtype=torch.float32)
    m_off = _make_offsets([16, 16, 16, 16])
    with pytest.raises(RuntimeError, match="UnsupportedPolicy|not enabled"):
        hypergemm.fp8_grouped_gemm_nt_contiguous(aq, bq, a_s, b_s, m_off, tile_policy="hetero_l2")
