"""Dedicated single-shape Nsight Compute (ncu) profiling entrypoint for HyperGEMM.

Avoids fragile `--launch-skip` indexing and unrelated 4096^3 warmup kernels:
  - Uses the installed `hypergemm` wheel (never shadows site-packages with source tree).
  - Runs 3 clean warmup iterations of the exact target shape BEFORE starting profiler capture.
  - Wraps ONLY the single target invocation in `cudaProfilerStart()` / `cudaProfilerStop()`
    so `ncu --profile-from-start off --kernel-name <regex>` captures the exact intended kernels.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
import hypergemm  # Strictly import installed package (never shadow with sys.path.insert(0, ...))


TARGET_KERNEL_REGEXES = {
    "dense_4096": {
        "ncu_filter": "regex:fp8_gemm",
        "required_patterns": [r"fp8_gemm"],
    },
    "moe_qwen3_t4096": {
        "ncu_filter": "regex:(quant_and_route|quant_1x128|plan_moe_tiles|fc1_.*swiglu_quant_kernel|fc2_grouped_finalize_kernel|det_reduce_fp32_kernel)",
        "required_patterns": [
            r"fc1_.*swiglu_quant_kernel",
            r"fc2_grouped_finalize_kernel",
            r"det_reduce_fp32_kernel",
        ],
    },
    "moe_qwen3_t16_eager": {
        "ncu_filter": "regex:(quant_and_route|quant_1x128|plan_moe_tiles|fc1_.*swiglu_quant_kernel|fc2_grouped_finalize_kernel|det_reduce_fp32_kernel)",
        "required_patterns": [
            r"fc1_.*swiglu_quant_kernel",
            r"fc2_grouped_finalize_kernel",
            r"det_reduce_fp32_kernel",
        ],
    },
    "moe_qwen3_t16_cg": {
        "ncu_filter": "regex:(quant_and_route|quant_1x128|plan_moe_tiles|fc1_.*swiglu_quant_kernel|fc2_grouped_finalize_kernel|det_reduce_fp32_kernel)",
        "required_patterns": [
            r"fc1_.*swiglu_quant_kernel",
            r"fc2_grouped_finalize_kernel",
            r"det_reduce_fp32_kernel",
        ],
    },
}


def _uniform_topk_ids(E: int, T: int, k: int, device: str = "cuda") -> torch.Tensor:
    idx = torch.arange(T * k, device=device, dtype=torch.int32)
    return (idx % E).view(T, k).contiguous()


def _quant_128x128(w: torch.Tensor):
    E, N, K = w.shape
    nb, kb = N // 128, K // 128
    wf = w.float().view(E, nb, 128, kb, 128)
    denom = wf.abs().amax(dim=(2, 4)).clamp(min=1e-12 * 448.0)
    scale = (denom / 448.0).contiguous()
    q = (wf * (448.0 / denom)[:, :, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(E, N, K).contiguous(), scale


def _run_dense_4096(warmup: int, cold_l2: bool):
    M = N = K = 4096
    torch.manual_seed(42)
    a = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn).contiguous()
    b = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn).contiguous()
    sa = torch.full((M, K // 128), 0.01, device="cuda", dtype=torch.float32)
    sb = torch.full((N // 128, K // 128), 0.01, device="cuda", dtype=torch.float32)
    out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    l2_buf = torch.empty((32 * 1024 * 1024,), dtype=torch.int32, device="cuda") if cold_l2 else None

    for _ in range(warmup):
        hypergemm.fp8_gemm_nt(a, b, sa, sb, out=out)
    torch.cuda.synchronize()
    if l2_buf is not None:
        l2_buf.fill_(1)
        torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStart()
    hypergemm.fp8_gemm_nt(a, b, sa, sb, out=out)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert torch.isfinite(out.float()).all(), "Non-finite output in dense_4096"


def _run_moe_qwen3(T: int, use_cg: bool, reduction_mode: str, warmup: int, cold_l2: bool):
    # Real Qwen3-30B-A3B-FP8 dimensions: E=128, top_k=8, H=2048, I=768
    E, k, H, I = 128, 8, 2048, 768
    torch.manual_seed(42)
    w1_q, w1_s = _quant_128x128(torch.randn((E, 2 * I, H), device="cuda", dtype=torch.bfloat16) * (0.5 / math.sqrt(H / 64.0)))
    w2_q, w2_s = _quant_128x128(torch.randn((E, H, I), device="cuda", dtype=torch.bfloat16) * (0.5 / math.sqrt(I / 64.0)))
    x = (torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    topk_ids = _uniform_topk_ids(E, T, k)
    topk_w = torch.full((T, k), 1.0 / k, device="cuda", dtype=torch.float32)
    det = reduction_mode == "fp32_det"
    ws_b = hypergemm.moe_workspace_bytes(T, E, k, H, I, False, False)
    ws = torch.empty((ws_b,), dtype=torch.uint8, device="cuda")
    out = torch.empty((T, H), device="cuda", dtype=torch.bfloat16)
    l2_buf = torch.empty((32 * 1024 * 1024,), dtype=torch.int32, device="cuda") if cold_l2 else None

    def _call():
        return hypergemm.fused_moe_fp8(
            x, w1_q, w2_q, w1_s, w2_s, topk_ids, topk_w,
            w1_order="gate_up", deterministic=det, reduction_mode=reduction_mode,
            workspace=ws, out=out,
        )

    if use_cg:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(max(warmup, 3)):
                _call()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            _call()
        torch.cuda.synchronize()
        if l2_buf is not None:
            l2_buf.fill_(1)
            torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        g.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    else:
        for _ in range(warmup):
            _call()
        torch.cuda.synchronize()
        if l2_buf is not None:
            l2_buf.fill_(1)
            torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        _call()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()

    assert torch.isfinite(out.float()).all(), f"Non-finite output in moe_qwen3 T={T}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=sorted(TARGET_KERNEL_REGEXES.keys()), required=True)
    ap.add_argument("--reduction-mode", choices=["fp32_det", "bf16_atomic"], default="fp32_det")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no-cold-l2", action="store_true")
    ap.add_argument("--print-filter-json", action="store_true", help="Print NCU filter & required patterns and exit")
    args = ap.parse_args()

    spec = dict(TARGET_KERNEL_REGEXES[args.target])
    if args.reduction_mode == "bf16_atomic" and "det_reduce_fp32_kernel" in spec["required_patterns"]:
        spec["required_patterns"] = [p for p in spec["required_patterns"] if p != r"det_reduce_fp32_kernel"]

    if args.print_filter_json:
        print(json.dumps(spec))
        return 0

    hg_file = hypergemm.__file__
    c_file = getattr(getattr(hypergemm, "_C", None), "__file__", "unknown")
    print(
        f"[profile_ncu_targets] target={args.target} reduction_mode={args.reduction_mode} | "
        f"python={sys.executable} | hypergemm={hg_file} | _C={c_file}",
        flush=True,
    )

    cold_l2 = not args.no_cold_l2
    if args.target == "dense_4096":
        _run_dense_4096(args.warmup, cold_l2)
    elif args.target == "moe_qwen3_t4096":
        _run_moe_qwen3(4096, False, args.reduction_mode, args.warmup, cold_l2)
    elif args.target == "moe_qwen3_t16_eager":
        _run_moe_qwen3(16, False, args.reduction_mode, args.warmup, cold_l2)
    elif args.target == "moe_qwen3_t16_cg":
        _run_moe_qwen3(16, True, args.reduction_mode, args.warmup, cold_l2)
    print(f"[profile_ncu_targets] target={args.target} COMPLETED CLEANLY", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
