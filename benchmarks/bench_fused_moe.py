"""M4 End-to-end Fused FP8 MoE benchmark (G4a-d: cold/hot, eager + CUDA Graph, 3 reduction modes)."""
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

import numpy as np
import torch
import hypergemm
from benchmarks.common import (
    L2Flusher,
    bench_cold_hot,
    bench_cudagraph,
    counts_to_topk_ids,
    make_routing_counts,
    nvml_snapshot,
)
from tests.ref import quant_fp8_128x128

# (suite, model, E, k, H, I, T, dist, use_cg)
CASES = [
    # Compute-bound G4a-c
    ("compute", "qwen3_30b", 128, 8, 2048, 768, 4096, "uniform", False),
    ("compute", "qwen3_30b", 128, 8, 2048, 768, 4096, "zipf_1.0", False),
    ("compute", "qwen3_30b", 128, 8, 2048, 768, 8192, "uniform", False),
    ("compute", "qwen3_30b", 128, 8, 2048, 768, 8192, "zipf_1.0", False),
    ("compute", "qwen3_235b", 128, 8, 4096, 1536, 4096, "uniform", False),
    ("compute", "qwen3_235b", 128, 8, 4096, 1536, 4096, "zipf_1.0", False),
    ("compute", "dsv3_ep8", 32, 2, 7168, 2048, 4096, "uniform", False),
    ("compute", "dsv3_ep8", 32, 2, 7168, 2048, 4096, "zipf_1.0", False),
    ("compute", "dsv3_ep8", 32, 2, 7168, 2048, 8192, "uniform", False),
    ("compute", "mixtral_8x7b", 8, 2, 4096, 14336, 1024, "uniform", False),
    ("compute", "mixtral_8x7b", 8, 2, 4096, 14336, 1024, "zipf_1.0", False),
    ("compute", "mixtral_8x7b", 8, 2, 4096, 14336, 2048, "uniform", False),
    ("compute", "mixtral_8x7b", 8, 2, 4096, 14336, 2048, "zipf_1.0", False),
    # Memory-bound G4d
    ("mem_cg", "qwen3_30b", 128, 8, 2048, 768, 1, "uniform", True),
    ("mem_cg", "qwen3_30b", 128, 8, 2048, 768, 4, "uniform", True),
    ("mem_cg", "qwen3_30b", 128, 8, 2048, 768, 16, "uniform", True),
    ("mem", "qwen3_30b", 128, 8, 2048, 768, 64, "uniform", False),
    ("mem", "qwen3_30b", 128, 8, 2048, 768, 256, "uniform", False),
    ("mem", "qwen3_30b", 128, 8, 2048, 768, 1024, "uniform", False),
    ("mem_cg", "qwen3_235b", 128, 8, 4096, 1536, 16, "uniform", True),
    ("mem", "qwen3_235b", 128, 8, 4096, 1536, 256, "uniform", False),
    ("mem", "qwen3_235b", 128, 8, 4096, 1536, 1024, "uniform", False),
    ("mem_cg", "dsv3_ep8", 32, 2, 7168, 2048, 16, "uniform", True),
    ("mem", "dsv3_ep8", 32, 2, 7168, 2048, 512, "uniform", False),
]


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
    ap.add_argument("--modes", default="fp32_det,fp32_atomic,bf16_atomic")
    ap.add_argument("--suite", default="all")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/experiments/m4_fused_moe/bench_fused_moe.csv"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    fl = L2Flusher(128)
    modes = args.modes.split(",")
    # Steady-state TDP warmup
    w = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    for _ in range(150):
        _ = w @ w
    torch.cuda.synchronize()
    del w
    print(f"GPU: {hypergemm.device_info()} | NVML: {nvml_snapshot()}", flush=True)

    with open(args.out, "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["suite", "model", "T", "dist", "cg", "actE", "mode", "cold_us", "cold_iqr", "hot_us", "tflops_cold", "gbs_weights_cold", "nvml"])
        cache_model = None
        w1 = w1s = w2 = w2s = None
        for suite, mname, E, k, H, I, T, dist, use_cg in CASES:
            if args.suite != "all" and suite != args.suite:
                continue
            if cache_model != mname:
                del w1, w1s, w2, w2s
                torch.cuda.empty_cache()
                torch.manual_seed(42)
                w1, w1s = quant_weights_chunked(E, 2 * I, H)
                w2, w2s = quant_weights_chunked(E, H, I)
                cache_model = mname
            counts = make_routing_counts(E, T, k, dist)
            actE = sum(1 for c in counts if c > 0)
            topk_ids = counts_to_topk_ids(counts, T, k, device="cuda")
            topk_weights = torch.full((T, k), 1.0 / k, device="cuda", dtype=torch.float32)
            x = torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.5
            out = torch.empty((T, H), device="cuda", dtype=torch.bfloat16)
            ws_b = hypergemm.moe_workspace_bytes(T, E, k, H, I, True, False)
            ws = torch.empty((ws_b,), dtype=torch.uint8, device="cuda")

            flops = 2.0 * (T * k) * 3 * I * H
            w_bytes = actE * 3.0 * I * H
            print(f"\n[{suite}] {mname} T={T} {dist} cg={use_cg} (actE={actE}/{E})", flush=True)
            for mode in modes:
                det = (mode == "fp32_det")
                fn = lambda m=mode, d=det: hypergemm.fused_moe_fp8(
                    x, w1, w2, w1s, w2s, topk_ids, topk_weights,
                    deterministic=d, reduction_mode=m, workspace=ws, out=out
                )
                if use_cg:
                    st = bench_cudagraph(fn, fl, cold_iters=25, hot_iters=30)
                else:
                    st = bench_cold_hot(fn, fl, cold_iters=12, hot_iters=8, warmup_ms=25.0)
                tf = flops / (st["cold_us"] * 1e6)
                gbs = w_bytes / (st["cold_us"] * 1e3)
                snap = nvml_snapshot()
                print(f"  {mode:12s} | cold={st['cold_us']:8.1f} (±{st['cold_iqr']:4.1f}) us | hot={st['hot_us']:8.1f} us | {tf:5.1f} TF | {gbs:5.1f} GB/s(w)", flush=True)
                cw.writerow([suite, mname, T, dist, int(use_cg), actE, mode,
                             f"{st['cold_us']:.2f}", f"{st['cold_iqr']:.2f}", f"{st['hot_us']:.2f}",
                             f"{tf:.2f}", f"{gbs:.1f}", snap])
                f.flush()
            del topk_ids, topk_weights, x, out, ws
            torch.cuda.empty_cache()
    print(f"\nNVML_END: {nvml_snapshot()} | DONE -> {args.out}")


if __name__ == "__main__":
    main()
