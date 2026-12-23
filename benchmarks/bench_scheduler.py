"""M3 Routing-aware scheduler ablation (S0/S1/S2/S3) with steady-state TDP warmup & interleaving."""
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

import numpy as np
import torch
import hypergemm
from benchmarks.common import L2Flusher, bench_cold_hot, make_routing_counts, nvml_snapshot
from tests.ref import quant_fp8_128x128, quant_fp8_1x128

DEFAULT_TRACE = os.environ.get("HYPERGEMM_SAGE_TRACE", "")

# (suite, model, E, k, H, I, T, dist)
CASES = [
    # Skewed G3 gate suite
    ("skew", "qwen3_30b", 128, 8, 2048, 768, 4096, "zipf_1.0"),
    ("skew", "qwen3_30b", 128, 8, 2048, 768, 4096, "zipf_1.3"),
    ("skew", "qwen3_30b", 128, 8, 2048, 768, 4096, "topk_only"),
    ("skew", "qwen3_30b", 128, 8, 2048, 768, 4096, "sage_all"),
    ("skew", "qwen3_30b", 128, 8, 2048, 768, 4096, "sage_l38"),
    ("skew", "qwen3_30b", 128, 8, 2048, 768, 8192, "zipf_1.0"),
    ("skew", "qwen3_30b", 128, 8, 2048, 768, 8192, "sage_l38"),
    ("skew", "qwen3_235b", 128, 8, 4096, 1536, 4096, "zipf_1.0"),
    ("skew", "qwen3_235b", 128, 8, 4096, 1536, 4096, "zipf_1.3"),
    ("skew", "qwen3_235b", 128, 8, 4096, 1536, 4096, "sage_l38"),
    ("skew", "dsv3_ep8", 32, 2, 7168, 2048, 4096, "zipf_1.0"),
    ("skew", "dsv3_ep8", 32, 2, 7168, 2048, 4096, "zipf_1.3"),
    ("skew", "dsv3_ep8", 32, 2, 7168, 2048, 4096, "sage_ep8_l38"),
    ("skew", "mixtral_8x7b", 8, 2, 4096, 14336, 1024, "zipf_1.0"),
    ("skew", "mixtral_8x7b", 8, 2, 4096, 14336, 2048, "zipf_1.0"),
    # Uniform guard suite (max regression <= 3%)
    ("unif", "qwen3_30b", 128, 8, 2048, 768, 4096, "uniform"),
    ("unif", "qwen3_30b", 128, 8, 2048, 768, 8192, "uniform"),
    ("unif", "qwen3_235b", 128, 8, 4096, 1536, 4096, "uniform"),
    ("unif", "dsv3_ep8", 32, 2, 7168, 2048, 4096, "uniform"),
    ("unif", "dsv3_ep8", 32, 2, 7168, 2048, 8192, "uniform"),
    ("unif", "mixtral_8x7b", 8, 2, 4096, 14336, 1024, "uniform"),
    ("unif", "mixtral_8x7b", 8, 2, 4096, 14336, 2048, "uniform"),
    # Memory-bound / decode sanity (not counted in compute-bound G3 gate)
    ("mem", "qwen3_30b", 128, 8, 2048, 768, 1024, "zipf_1.0"),
    ("mem", "qwen3_30b", 128, 8, 2048, 768, 256, "zipf_1.0"),
]


def load_sage_counts(trace_path: str, dist: str, E: int, T: int, k: int):
    hist = np.zeros(256, dtype=np.float64)
    target_layer = None
    if "_l" in dist:
        target_layer = int(dist.split("_l")[1])
    with open(trace_path) as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            if target_layer is not None and int(row["layer"]) != target_layer:
                continue
            for e in row["experts"].split(","):
                ei = int(e)
                if 0 <= ei < 256:
                    hist[ei] += 1.0
    if E == 128:
        # Fold 256 experts into 128 by summing adjacent pairs
        p = hist.reshape(128, 2).sum(axis=1)
    elif E == 32 and "ep8" in dist:
        # Exact EP8 rank-0 slice (experts 0..31) of 256-expert router
        p = hist[:32].copy()
    else:
        p = hist[:E].copy()
    if p.sum() == 0:
        p = np.ones(E, dtype=np.float64)
    # Capped proportional scaling so sum == T * k and max <= T
    M_tot = T * k
    counts = np.zeros(E, dtype=np.int64)
    caps = np.full(E, T, dtype=np.int64)
    rem = M_tot
    active = p > 0
    while rem > 0 and active.any():
        pa = np.where(active, p, 0.0)
        if pa.sum() == 0:
            break
        pa /= pa.sum()
        raw = pa * rem
        add = np.minimum(np.floor(raw).astype(np.int64), caps - counts)
        if add.sum() == 0:
            idx = int(np.argmax(np.where(active, raw - np.floor(raw), -1.0)))
            counts[idx] += 1
            rem -= 1
        else:
            counts += add
            rem -= int(add.sum())
        active = (p > 0) & (counts < caps)
    # If all positive experts hit cap T, spill remainder onto remaining zero experts deterministically
    if rem > 0:
        for e in range(E):
            take = min(rem, int(caps[e] - counts[e]))
            counts[e] += take
            rem -= take
            if rem == 0:
                break
    return counts.tolist()


def get_counts(E, T, k, dist, trace_path):
    if dist.startswith("sage_"):
        if not os.path.exists(trace_path):
            return None
        return load_sage_counts(trace_path, dist, E, T, k)
    c = make_routing_counts(E, T, k, dist)
    # Deterministic permutation for zipf so hot experts aren't artificially at index 0
    if dist.startswith("zipf_"):
        rng = np.random.default_rng(12345 + E + T)
        perm = rng.permutation(E)
        c = [c[int(i)] for i in perm]
    return c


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
    ap.add_argument("--policies", default="auto,static_128,static_64,ramp_rt,two_bucket,hetero_l2")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--trace", default=DEFAULT_TRACE)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/experiments/m3_scheduler/bench_scheduler.csv"))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fl = L2Flusher(128)
    policies = args.policies.split(",")

    # Steady-state TDP warmup (~3s) so GPU reaches steady-state 180W clock before timing
    w = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    for _ in range(250):
        _ = w @ w
    torch.cuda.synchronize()
    del w
    print(f"GPU: {hypergemm.device_info()} | NVML(post-warmup): {nvml_snapshot()}", flush=True)

    # Plan overhead proxy: all-zero m_offsets at E=256 (hot CUDA Graph replay)
    E_p = 256
    aq_p = torch.zeros((64, 128), device="cuda", dtype=torch.float8_e4m3fn)
    bq_p = torch.zeros((E_p, 128, 128), device="cuda", dtype=torch.float8_e4m3fn)
    sa_p = torch.ones((64, 1), device="cuda", dtype=torch.float32)
    sb_p = torch.ones((E_p, 1, 1), device="cuda", dtype=torch.float32)
    mo_p = torch.zeros((E_p + 1,), device="cuda", dtype=torch.int32)
    o_p = torch.empty((64, 128), device="cuda", dtype=torch.bfloat16)
    ws_p = torch.empty((hypergemm.grouped_gemm_workspace_bytes(E_p, 64, 128, 128),), dtype=torch.uint8, device="cuda")
    for pol in [p for p in ["static_128", "ramp_rt", "two_bucket", "hetero_l2"] if p in policies]:
        st = bench_cold_hot(lambda p=pol: hypergemm.fp8_grouped_gemm_nt_contiguous(aq_p, bq_p, sa_p, sb_p, mo_p, out=o_p, workspace=ws_p, tile_policy=p), fl, cold_iters=10, hot_iters=40, warmup_ms=15.0)
        print(f"  [empty E=256 plan+launch] {pol:12s}: hot={st['hot_us']:.2f} us", flush=True)
    del aq_p, bq_p, sa_p, sb_p, mo_p, o_p, ws_p

    summary = {"skew": {p: [] for p in policies}, "unif": {p: [] for p in policies}, "mem": {p: [] for p in policies}}
    all_rows = []

    with open(args.out, "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["suite", "model", "T", "dist", "E", "actE", "max_m", "M_tot", "pad128_pct", "pad64_pct",
                     "policy", "g1_cold_us", "g2_cold_us", "sum_cold_us", "sum_spread_us", "sum_tf", "vs_auto", "nvml"])
        cache_model = None
        w1 = w1s = w2 = w2s = None
        for suite, mname, E, k, H, I, T, dist in CASES:
            counts = get_counts(E, T, k, dist, args.trace)
            if counts is None:
                continue
            if cache_model != mname:
                del w1, w1s, w2, w2s
                torch.cuda.empty_cache()
                torch.manual_seed(42)
                w1, w1s = quant_weights_chunked(E, 2 * I, H)
                w2, w2s = quant_weights_chunked(E, H, I)
                cache_model = mname
            M_tot = sum(counts)
            actE = sum(1 for c in counts if c > 0)
            max_m = max(counts)
            p128 = 100.0 * (sum(math.ceil(c / 128) * 128 for c in counts if c > 0) - M_tot) / M_tot
            p64 = 100.0 * (sum(math.ceil(c / 64) * 64 for c in counts if c > 0) - M_tot) / M_tot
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

            # Interleaved rounds (forward on even, reversed on odd) to cancel TDP clock drift
            g1_r = {p: [] for p in policies}
            g2_r = {p: [] for p in policies}
            for r_idx in range(args.rounds):
                order = policies if (r_idx % 2 == 0) else list(reversed(policies))
                for pol in order:
                    s1 = bench_cold_hot(lambda p=pol: hypergemm.fp8_grouped_gemm_nt_contiguous(a1, w1, a1s, w1s, m_off, out=o1, workspace=ws, tile_policy=p), fl, cold_iters=args.iters, hot_iters=3, warmup_ms=15.0)
                    s2 = bench_cold_hot(lambda p=pol: hypergemm.fp8_grouped_gemm_nt_contiguous(a2, w2, a2s, w2s, m_off, out=o2, workspace=ws, tile_policy=p), fl, cold_iters=args.iters, hot_iters=3, warmup_ms=15.0)
                    g1_r[pol].append(s1["cold_us"])
                    g2_r[pol].append(s2["cold_us"])
            snap = nvml_snapshot()
            med = {}
            for pol in policies:
                m1 = float(np.median(g1_r[pol]))
                m2 = float(np.median(g2_r[pol]))
                sums = [g1_r[pol][i] + g2_r[pol][i] for i in range(args.rounds)]
                med[pol] = (m1, m2, m1 + m2, max(sums) - min(sums))

            base_us = med["auto"][2] if "auto" in med else med[policies[0]][2]
            print(f"\n[{suite}] {mname} T={T} {dist} (actE={actE}/{E}, max_m={max_m}, pad128={p128:.1f}%, pad64={p64:.1f}%) | {snap}", flush=True)
            row_map = {"suite": suite, "label": f"{mname}_T{T}_{dist}"}
            for pol in policies:
                m1, m2, ms, sp = med[pol]
                tf = 2.0 * M_tot * 3 * I * H / (ms * 1e6)
                rel = base_us / ms  # > 1.0 means faster than auto (S0)
                print(f"  {pol:12s} | g1={m1:7.1f} g2={m2:7.1f} sum={ms:7.1f} (±{sp/2:4.1f}) us | {tf:5.1f} TF | vs_S0={rel:.4f}x", flush=True)
                cw.writerow([suite, mname, T, dist, E, actE, max_m, M_tot, f"{p128:.1f}", f"{p64:.1f}",
                             pol, f"{m1:.2f}", f"{m2:.2f}", f"{ms:.2f}", f"{sp:.2f}", f"{tf:.2f}", f"{rel:.4f}", snap])
                summary[suite][pol].append(rel)
                row_map[pol] = ms
            f.flush()
            all_rows.append(row_map)
            del a1, a1s, a2, a2s, o1, o2, ws, m_off
            torch.cuda.empty_cache()

    print("\n=== G3 PARSIMONY SUMMARY (geomean speedup vs auto S0) ===")
    for suite in ["skew", "unif", "mem"]:
        if not summary[suite][policies[0]]:
            continue
        print(f"Suite [{suite}] (n={len(summary[suite][policies[0]])}):")
        for pol in policies:
            vals = summary[suite][pol]
            gm = float(np.exp(np.mean(np.log(vals))))
            mn, mx = min(vals), max(vals)
            print(f"  {pol:12s}: geomean={gm:.4f}x  min={mn:.4f}x  max={mx:.4f}x")
    print(f"DONE -> {args.out}")


if __name__ == "__main__":
    main()
