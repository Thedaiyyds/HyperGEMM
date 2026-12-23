"""M0 smoke tests: package import, device props, and legacy QMMA.16832.F32 reference vs FP64."""
import torch
import pytest

import hypergemm
from tests.ref import quant_fp8_1x128, quant_fp8_128x128, ref_fp8_gemm_fp64, check_metrics


def test_device_info_reports_sm120_family():
    info = hypergemm.device_info()
    assert info["cc_major"] == 12
    assert info["sm_count"] > 0
    assert info["l2_bytes"] > 0
    assert info["smem_per_block_optin"] >= 99 * 1024


def test_legacy_qmma_ref_matches_fp64():
    torch.manual_seed(0)
    M, N, K = 33, 128, 256
    a_bf = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.7
    b_bf = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    aq, a_s = quant_fp8_1x128(a_bf)
    bq, b_s = quant_fp8_128x128(b_bf)
    got = hypergemm.fp8_gemm_nt_legacy_ref(aq, bq, a_s, b_s)
    assert got.shape == (M, N) and got.dtype == torch.float32
    ref = ref_fp8_gemm_fp64(aq, bq, a_s, b_s, "MK", "NK")
    m = check_metrics(got, ref, rel_l2_max=1e-5, cos_min=0.999999)
    assert m["rel_l2"] <= 1e-5


def test_legacy_qmma_ref_all_zero_and_scales_km_kn():
    torch.manual_seed(1)
    M, N, K = 16, 128, 128
    a_bf = torch.zeros((M, K), device="cuda", dtype=torch.bfloat16)
    b_bf = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    aq, a_s = quant_fp8_1x128(a_bf)
    bq, b_s = quant_fp8_128x128(b_bf)
    got = hypergemm.fp8_gemm_nt_legacy_ref(aq, bq, a_s.t().contiguous(), b_s.t().contiguous(),
                                           a_scale_layout="KM", b_scale_layout="KN")
    assert torch.all(got == 0.0)
