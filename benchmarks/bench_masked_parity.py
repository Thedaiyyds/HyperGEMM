"""Reproducible masked vs contiguous grouped FP8 GEMM parity benchmark (Gate G2)."""
import argparse
import csv
import os
import sys
import warnings

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)
try:
    import hypergemm  # noqa: F401 - prefer installed wheel
except ImportError:
    sys.path.append(os.path.join(ROOT, "python"))

import torch
import hypergemm
from benchmarks.common import L2Flusher, bench_cold_hot, nvml_snapshot

CASES = [
    ("qwen3_30b_T4096_g1", 128, 256, 256, 1536, 2048),
    ("qwen3_30b_T8192_g1", 128, 512, 512, 1536, 2048),
    ("dsv3_ep8_T4096_g1", 32, 256, 256, 4096, 7168),
    ("dsv3_ep8_T8192_g1", 32, 512, 512, 4096, 7168),
    ("mixtral_T1024_g1", 8, 256, 256, 28672, 4096),
    ("dsv3_ep8_decode_m16_pad128", 32, 16, 128, 4096, 7168),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/experiments/m2_grouped/bench_masked_parity.csv"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    torch.manual_seed(0)
    flusher = L2Flusher(128)
    w = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    for _ in range(150):
        _ = w @ w
    torch.cuda.synchronize()
    del w

    rows = []
    for name, E, m_active, m_max, N, K in CASES:
        M_tot = E * m_active
        a_c = (torch.randn((M_tot, K), device="cuda", dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
        sfa_c = torch.ones((M_tot, K // 128), device="cuda", dtype=torch.float32) * 0.1
        b = (torch.randn((E, N, K), device="cuda", dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
        sfb = torch.ones((E, N // 128, K // 128), device="cuda", dtype=torch.float32) * 0.1
        offs = torch.arange(0, E + 1, device="cuda", dtype=torch.int32) * m_active
        out_c = torch.empty((M_tot, N), device="cuda", dtype=torch.bfloat16)

        a_m = torch.zeros((E, m_max, K), device="cuda", dtype=torch.float8_e4m3fn)
        a_m[:, :m_active, :] = a_c.view(E, m_active, K)
        sfa_m = torch.ones((E, m_max, K // 128), device="cuda", dtype=torch.float32) * 0.1
        masked_m = torch.full((E,), m_active, device="cuda", dtype=torch.int32)
        out_m = torch.empty((E, m_max, N), device="cuda", dtype=torch.bfloat16)

        tc_list, tm_list = [], []
        for r_idx in range(args.rounds):
            if r_idx % 2 == 0:
                tc_list.append(bench_cold_hot(lambda: hypergemm.fp8_grouped_gemm_nt_contiguous(a_c, b, sfa_c, sfb, offs, out=out_c), flusher, cold_iters=15, hot_iters=5, warmup_ms=20.0)["cold_us"])
                tm_list.append(bench_cold_hot(lambda: hypergemm.fp8_grouped_gemm_nt_masked(a_m, b, sfa_m, sfb, masked_m, out=out_m), flusher, cold_iters=15, hot_iters=5, warmup_ms=20.0)["cold_us"])
            else:
                tm_list.append(bench_cold_hot(lambda: hypergemm.fp8_grouped_gemm_nt_masked(a_m, b, sfa_m, sfb, masked_m, out=out_m), flusher, cold_iters=15, hot_iters=5, warmup_ms=20.0)["cold_us"])
                tc_list.append(bench_cold_hot(lambda: hypergemm.fp8_grouped_gemm_nt_contiguous(a_c, b, sfa_c, sfb, offs, out=out_c), flusher, cold_iters=15, hot_iters=5, warmup_ms=20.0)["cold_us"])
        tc = sorted(tc_list)[args.rounds // 2]
        tm = sorted(tm_list)[args.rounds // 2]
        flops = 2.0 * E * m_active * N * K
        tf_c = flops / (tc * 1e6)
        tf_m = flops / (tm * 1e6)
        ratio = tm / tc
        snap = nvml_snapshot()
        print(f"{name:28s} contig={tc:8.1f}us ({tf_c:5.1f} TF)  masked={tm:8.1f}us ({tf_m:5.1f} TF)  ratio={ratio:.3f}x  | {snap}")
        rows.append(dict(name=name, E=E, m_active=m_active, m_max=m_max, N=N, K=K, contig_us=round(tc, 2), masked_us=round(tm, 2), contig_tf=round(tf_c, 2), masked_tf=round(tf_m, 2), ratio=round(ratio, 4), nvml=snap))

    with open(args.out, "w", newline="") as f:
        cw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        cw.writeheader()
        cw.writerows(rows)


if __name__ == "__main__":
    main()
