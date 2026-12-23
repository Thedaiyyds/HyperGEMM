"""M2/M3 Grouped FP8 NT GEMM benchmark across 4 MoE shapes (cold/hot 128 MiB L2 flush)."""
import argparse
import csv
import math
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
from benchmarks.common import L2Flusher, bench_cold_hot, make_routing_counts, nvml_snapshot
from tests.ref import quant_fp8_128x128, quant_fp8_1x128

CASES = [
    # (model, E, k, H, I, T, dist)
    ("qwen3_30b", 128, 8, 2048, 768, 1024, "uniform"),
    ("qwen3_30b", 128, 8, 2048, 768, 4096, "uniform"),
    ("qwen3_30b", 128, 8, 2048, 768, 4096, "zipf_1.0"),
    ("qwen3_30b", 128, 8, 2048, 768, 8192, "uniform"),
    ("qwen3_30b", 128, 8, 2048, 768, 8192, "zipf_1.0"),
    ("qwen3_235b", 128, 8, 4096, 1536, 4096, "uniform"),
    ("qwen3_235b", 128, 8, 4096, 1536, 4096, "zipf_1.0"),
    ("dsv3_ep8", 32, 2, 7168, 2048, 4096, "uniform"),
    ("dsv3_ep8", 32, 2, 7168, 2048, 4096, "zipf_1.0"),
    ("dsv3_ep8", 32, 2, 7168, 2048, 8192, "uniform"),
    ("mixtral_8x7b", 8, 2, 4096, 14336, 1024, "uniform"),
    ("mixtral_8x7b", 8, 2, 4096, 14336, 1024, "zipf_1.0"),
    ("mixtral_8x7b", 8, 2, 4096, 14336, 2048, "uniform"),
    ("mixtral_8x7b", 8, 2, 4096, 14336, 2048, "zipf_1.0"),
]


def _make_offsets(counts):
    off = [0]
    for c in counts:
        off.append(off[-1] + c)
    return torch.tensor(off, dtype=torch.int32, device="cuda")


def quant_weights_chunked(E, N, K):
    wq = torch.empty((E, N, K), device="cuda", dtype=torch.float8_e4m3fn)
    ws = torch.empty((E, N // 128, K // 128), device="cuda", dtype=torch.float32)
    step = max(1, min(E, 16))
    for e in range(0, E, step):
        c = min(step, E - e)
        t = torch.randn((c, N, K), device="cuda", dtype=torch.bfloat16) * 0.05
        q, s = quant_fp8_128x128(t)
        wq[e : e + c] = q
        ws[e : e + c] = s
        del t, q, s
    torch.cuda.empty_cache()
    return wq, ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", default="auto,static_128,static_64,static_32")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/experiments/m2_grouped/bench_grouped.csv"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fl = L2Flusher(128)
    policies = args.policies.split(",")
    print(f"GPU: {hypergemm.device_info()} | NVML: {nvml_snapshot()}")

    with open(args.out, "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["model", "T", "dist", "M_tot", "pad128_pct", "policy", "g1_cold_us", "g2_cold_us", "sum_cold_us", "g1_tf", "sum_tf"])
        cache_model = None
        w1 = w1s = w2 = w2s = None
        for mname, E, k, H, I, T, dist in CASES:
            if cache_model != mname:
                del w1, w1s, w2, w2s
                torch.cuda.empty_cache()
                torch.manual_seed(42)
                w1, w1s = quant_weights_chunked(E, 2 * I, H)
                w2, w2s = quant_weights_chunked(E, H, I)
                cache_model = mname
            counts = make_routing_counts(E, T, k, dist)
            M_tot = T * k
            p128 = 100.0 * (sum(math.ceil(c / 128) * 128 for c in counts if c > 0) - M_tot) / M_tot
            m_off = _make_offsets(counts)
            a1, a1s = quant_fp8_1x128(torch.randn((M_tot, H), device="cuda", dtype=torch.bfloat16) * 0.5)
            a2, a2s = quant_fp8_1x128(torch.randn((M_tot, I), device="cuda", dtype=torch.bfloat16) * 0.5)
            o1 = torch.empty((M_tot, 2 * I), device="cuda", dtype=torch.bfloat16)
            o2 = torch.empty((M_tot, H), device="cuda", dtype=torch.bfloat16)
            ws_b = max(
                hypergemm.grouped_gemm_workspace_bytes(E, M_tot, 2 * I, H),
                hypergemm.grouped_gemm_workspace_bytes(E, M_tot, H, I),
            )
            ws = torch.empty((ws_b,), dtype=torch.uint8, device="cuda")
            print(f"\n=== {mname} T={T} {dist} (M_tot={M_tot}, pad128={p128:.1f}%) ===", flush=True)
            for pol in policies:
                try:
                    st1 = bench_cold_hot(lambda: hypergemm.fp8_grouped_gemm_nt_contiguous(a1, w1, a1s, w1s, m_off, out=o1, workspace=ws, tile_policy=pol), fl, cold_iters=12, hot_iters=10)
                    st2 = bench_cold_hot(lambda: hypergemm.fp8_grouped_gemm_nt_contiguous(a2, w2, a2s, w2s, m_off, out=o2, workspace=ws, tile_policy=pol), fl, cold_iters=12, hot_iters=10)
                    s_us = st1["cold_us"] + st2["cold_us"]
                    g1_tf = 2.0 * M_tot * (2 * I) * H / (st1["cold_us"] * 1e6)
                    sum_tf = 2.0 * M_tot * 3 * I * H / (s_us * 1e6)
                    print(f"  {pol:12s} | g1={st1['cold_us']:7.1f} ({g1_tf:5.1f} TF) g2={st2['cold_us']:7.1f} | sum={s_us:7.1f} us ({sum_tf:5.1f} TF)", flush=True)
                    cw.writerow([mname, T, dist, M_tot, f"{p128:.1f}", pol, f"{st1['cold_us']:.2f}", f"{st2['cold_us']:.2f}", f"{s_us:.2f}", f"{g1_tf:.2f}", f"{sum_tf:.2f}"])
                    f.flush()
                except Exception as ex:
                    print(f"  {pol:12s} FAIL: {str(ex).splitlines()[0][:100]}", flush=True)
            del a1, a1s, a2, a2s, o1, o2, ws, m_off
            torch.cuda.empty_cache()
    print(f"\nNVML_END: {nvml_snapshot()} | DONE -> {args.out}")


if __name__ == "__main__":
    main()
