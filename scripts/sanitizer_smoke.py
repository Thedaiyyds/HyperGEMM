"""Focused kernel-coverage harness for NVIDIA Compute Sanitizer (memcheck/racecheck/synccheck).

Exercises every core HyperGEMM CUDA kernel with compact shapes that cross tile/warp/stage
boundaries so each sanitizer tool completes cleanly without excessive runtime:
  1. Dense FP8 GEMM: variants V0..V5 (BF16 & FP32), MK & KM a_scale, non-multiple M.
  2. Grouped Contiguous FP8 GEMM: static BM=16/32/64/128 + ALL_SCHED S1/S2/S3 (if compiled),
     empty experts, ragged tails.
  3. Grouped Masked FP8 GEMM: BM=16/32/64/128 paths + empty expert.
  4. Fused MoE FP8:
     - Stage 0: quant_and_route_small_kernel, quant_1x128_bf16_kernel, route_small_kernel,
                multi-CTA route_{zero_cursors,hist,prefix,scatter}_kernel.
     - Stage 1: Fc1Cfg16, Fc1Cfg32, Fc1Cfg64, FC1-B (BM=128), a_scale_eps=0.0, up_gate & gate_up.
     - Stage 2: FC2 BM=16/32/64/128 x (fp32_det + det_reduce_fp32_kernel,
                fp32_atomic + cast_fp32_to_bf16_kernel, bf16_atomic, do_finalize=False).
"""
import argparse
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)
try:
    import hypergemm  # noqa: F401 - prefer installed wheel
except ImportError:
    sys.path.append(os.path.join(ROOT, "python"))

import hypergemm
from tests.ref import quant_fp8_1x128, quant_fp8_128x128


def run_dense():
    print("[sanitizer] 1/4 Dense FP8 GEMM (V0..V5, BF16 & FP32, MK & KM, stage wrap-around)...", flush=True)
    torch.manual_seed(1)
    M, N, K = 137, 256, 512
    aq, a_s = quant_fp8_1x128(torch.randn((M, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((N, K), device="cuda", dtype=torch.bfloat16))
    a_skm = a_s.t().contiguous()
    for v in range(6):
        y = torch.ops.hypergemm.fp8_gemm_nt(aq, bq, a_s, b_s, "MK", "NK", torch.bfloat16, v)
        assert not torch.isnan(y).any()
    y_fp32 = torch.ops.hypergemm.fp8_gemm_nt(aq, bq, a_skm, b_s.t().contiguous(), "KM", "KN", torch.float32, 0)
    assert not torch.isnan(y_fp32).any()
    torch.cuda.synchronize()


def run_grouped(all_sched: bool):
    print(f"[sanitizer] 2/4 Grouped Contiguous FP8 GEMM (all_sched={all_sched})...", flush=True)
    torch.manual_seed(2)
    counts = [0, 17, 65, 135, 3, 0]
    E, N, K = len(counts), 256, 512
    M_tot = sum(counts)
    aq, a_s = quant_fp8_1x128(torch.randn((M_tot, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16))
    off = [0]
    for c in counts:
        off.append(off[-1] + c)
    m_off = torch.tensor(off, dtype=torch.int32, device="cuda")

    policies = ["auto", "static_16", "static_32", "static_64", "static_128"]
    if all_sched:
        policies += ["ramp_rt", "two_bucket", "hetero_l2"]
    for pol in policies:
        y = hypergemm.fp8_grouped_gemm_nt_contiguous(
            aq, bq, a_s, b_s, m_off, out_dtype=torch.bfloat16, tile_policy=pol
        )
        assert not torch.isnan(y).any()
    # All-empty check under all policies
    m_zero = torch.zeros((E + 1,), dtype=torch.int32, device="cuda")
    for pol in policies:
        hypergemm.fp8_grouped_gemm_nt_contiguous(aq, bq, a_s, b_s, m_zero, tile_policy=pol)
    torch.cuda.synchronize()


def run_masked():
    print("[sanitizer] 3/4 Grouped Masked FP8 GEMM...", flush=True)
    torch.manual_seed(3)
    E, max_M, N, K = 4, 135, 256, 512
    aq = torch.empty((E, max_M, K), device="cuda", dtype=torch.float8_e4m3fn)
    a_s = torch.empty((E, max_M, K // 128), device="cuda", dtype=torch.float32)
    for e in range(E):
        aq[e], a_s[e] = quant_fp8_1x128(torch.randn((max_M, K), device="cuda", dtype=torch.bfloat16))
    bq, b_s = quant_fp8_128x128(torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16))
    mm = torch.tensor([0, 17, 65, 135], dtype=torch.int32, device="cuda")
    y = hypergemm.fp8_grouped_gemm_nt_masked(aq, bq, a_s, b_s, mm, out_dtype=torch.bfloat16)
    assert not torch.isnan(y).any()
    torch.cuda.synchronize()


def run_fused_moe():
    print("[sanitizer] 4/4 Fused MoE FP8 (all FC1/FC2 tiles, Stage-0 paths, reduction modes, stage wrap-around)...", flush=True)
    torch.manual_seed(4)
    E, H, I = 4, 512, 512
    w1, w1s = quant_fp8_128x128(torch.randn((E, 2 * I, H), device="cuda", dtype=torch.bfloat16) * 0.08)
    w2, w2s = quant_fp8_128x128(torch.randn((E, H, I), device="cuda", dtype=torch.bfloat16) * 0.08)

    # Cover FC1-16, FC1-32, FC1-64, FC1-B(128) + quant_and_route_small + all 3 reduction modes + unfinalized
    for T, pol, rmode, det, eps, w1_ord in [
        (9, "static_16", "fp32_det", True, 0.0, "gate_up"),
        (25, "static_32", "fp32_atomic", False, 1e-12, "up_gate"),
        (55, "static_64", "bf16_atomic", False, 1e-12, "gate_up"),
        (135, "static_128", "fp32_det", True, 0.0, "gate_up"),
    ]:
        x = torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.5
        if eps == 0.0:
            x[0].zero_()
        ids = torch.randint(0, E, (T, 2), device="cuda", dtype=torch.int32)
        ids[-1, 0] = -1  # invalid expert id edge
        wts = torch.softmax(torch.randn((T, 2), device="cuda", dtype=torch.float32), dim=-1)
        y = hypergemm.fused_moe_fp8(
            x, w1, w2, w1s, w2s, ids, wts,
            w1_order=w1_ord, a_scale_eps=eps, deterministic=det,
            reduction_mode=rmode, tile_policy=pol,
        )
        assert not torch.isnan(y).any()

    # Pre-quantized FP8 input (exercises route_small_kernel) + do_finalize=False
    x_q, a1s = quant_fp8_1x128(torch.randn((17, H), device="cuda", dtype=torch.bfloat16) * 0.5)
    ids1 = torch.randint(0, E, (17, 1), device="cuda", dtype=torch.int32)
    wts1 = torch.ones((17, 1), device="cuda", dtype=torch.float32)
    fc2_u, tmap, moff = hypergemm.fused_moe_fp8(
        x_q, w1, w2, w1s, w2s, ids1, wts1,
        a1_scale=a1s, apply_router_weight_on_input=True, do_finalize=False,
    )
    assert not torch.isnan(fc2_u).any()

    # Large M_cap > 1024 (exercises quant_1x128_bf16_kernel + multi-CTA route_zero/hist/prefix/scatter + FC1-B)
    T_big = 520
    x_big = torch.randn((T_big, H), device="cuda", dtype=torch.bfloat16) * 0.5
    ids_big = torch.randint(0, E, (T_big, 2), device="cuda", dtype=torch.int32)
    wts_big = torch.softmax(torch.randn((T_big, 2), device="cuda", dtype=torch.float32), dim=-1)
    y_big = hypergemm.fused_moe_fp8(
        x_big, w1, w2, w1s, w2s, ids_big, wts_big,
        deterministic=False, reduction_mode="fp32_atomic", tile_policy="auto",
    )
    assert not torch.isnan(y_big).any()
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-sched", action="store_true")
    args = ap.parse_args()
    run_dense()
    run_grouped(args.all_sched)
    run_masked()
    run_fused_moe()
    print("[sanitizer] ALL KERNELS COMPLETED CLEANLY", flush=True)


if __name__ == "__main__":
    main()
