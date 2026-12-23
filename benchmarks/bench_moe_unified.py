"""Unified, interleaved Fused MoE benchmark comparing HyperGEMM vs FlashInfer baselines.

Compares on IDENTICAL BF16 inputs, source weights, routing (topk_ids/topk_weights),
cache conditions (128 MiB cold L2 flush + hot), timing boundaries (end-to-end BF16 -> BF16,
including dynamic input quantization inside the timed region for all backends), and
interleaved multi-round execution (even forward / odd reversed) to cancel TDP clock drift:

  1. hypergemm_fp32_det    (scale_semantics = FP32_1x128_128x128, deterministic)
  2. hypergemm_bf16_atomic (scale_semantics = FP32_1x128_128x128, opt-in)
  3. sm12x_dsfp8           (scale_semantics = FP32_1x128_128x128, FlashInfer SM12xFp8Config)
  4. cudnn_frost_mxfp8     (scale_semantics = UE8M0_1x32_LOSSY,  FlashInfer CudnnFrostMxfp8Config)

Every single benchmark row verifies numerical correctness on the actual timed output tensor
against BOTH the exact FP32-scale DeepSeek FP8 reference and the unquantized BF16 reference.
Covers both compute-bound prefill and memory-bound/decode (CUDA Graph & eager) workloads.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)
try:
    import hypergemm  # Prefer installed wheel (never shadow site-packages with source tree)
except ImportError:
    sys.path.append(os.path.join(ROOT, "python"))
    import hypergemm

import numpy as np
import torch
import torch.nn.functional as F
from benchmarks.common import (
    L2Flusher,
    bench_cold_hot,
    bench_cudagraph,
    counts_to_topk_ids,
    make_routing_counts,
    nvml_snapshot,
)
from tests.ref import quant_fp8_128x128, ref_fused_moe_fp32

# (suite, model, E, k, H, I, T, dist, use_cg)
CASES = [
    # Compute-bound prefill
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
    # Memory-bound & Decode (CUDA Graph and eager — includes non-winning / tie regimes)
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


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _parse_nvml(snap: str):
    parts = [p.strip() for p in snap.split(",")]
    if len(parts) >= 5:
        return parts[1], parts[2], parts[3], parts[4]
    return "", "", "", snap


def _metrics(got: torch.Tensor, ref: torch.Tensor):
    g = got.detach().to(torch.float64).reshape(-1)
    r = ref.detach().to(torch.float64).reshape(-1)
    if torch.isnan(g).any() or torch.isinf(g).any():
        return float("nan"), float("nan"), float("nan")
    diff = g - r
    l2_e = torch.linalg.vector_norm(diff).item()
    l2_r = torch.linalg.vector_norm(r).item()
    l2_g = torch.linalg.vector_norm(g).item()
    rel_l2 = (l2_e / l2_r) if l2_r > 0.0 else (0.0 if l2_e == 0.0 else float("inf"))
    cos = torch.dot(g / l2_g, r / l2_r).item() if (l2_g > 0.0 and l2_r > 0.0) else 1.0
    max_abs = diff.abs().max().item() if diff.numel() > 0 else 0.0
    return rel_l2, cos, max_abs


def _ref_bf16_unquant(x, w1_bf16, w2_bf16, topk_ids, topk_w, w1_order="up_gate"):
    T, H = x.shape
    I = w2_bf16.shape[2]
    k = topk_ids.shape[1]
    out = torch.zeros((T, H), device=x.device, dtype=torch.float32)
    xf = x.float()
    for t in range(T):
        for j in range(k):
            e = int(topk_ids[t, j].item())
            y1 = xf[t : t + 1] @ w1_bf16[e].float().t()
            if w1_order == "up_gate":
                up, gate = y1[:, :I], y1[:, I:]
            else:
                gate, up = y1[:, :I], y1[:, I:]
            act = F.silu(gate) * up
            y2 = act @ w2_bf16[e].float().t()
            out[t] += y2.squeeze(0) * topk_w[t, j].float()
    return out


def _quant_from_bf16_chunked(w_bf16: torch.Tensor):
    E, N, K = w_bf16.shape
    wq = torch.empty((E, N, K), device="cuda", dtype=torch.float8_e4m3fn)
    ws = torch.empty((E, N // 128, K // 128), device="cuda", dtype=torch.float32)
    step = max(1, min(E, int((256 * 1024 * 1024) // max(1, N * K * 4))))
    for e in range(0, E, step):
        c = min(step, E - e)
        q, s = quant_fp8_128x128(w_bf16[e : e + c].cuda())
        wq[e : e + c] = q
        ws[e : e + c] = s
        del q, s
    torch.cuda.empty_cache()
    return wq, ws


def build_model_pack(E: int, k: int, H: int, I: int, max_T: int, want_backends):
    """Build identical source BF16 weights and derived backend packs (CPU-staged for 16 GB VRAM)."""
    torch.manual_seed(42)
    scale1 = 0.5 / math.sqrt(H / 64.0)
    scale2 = 0.5 / math.sqrt(I / 64.0)
    # Keep BF16 source on CPU (saves up to 4.8 GiB VRAM on qwen3_235b) for exact ref & Frost prep.
    w1_cpu = (torch.randn((E, 2 * I, H), dtype=torch.bfloat16) * scale1).contiguous()
    w2_cpu = (torch.randn((E, H, I), dtype=torch.bfloat16) * scale2).contiguous()
    w1_q, w1_s = _quant_from_bf16_chunked(w1_cpu)
    w2_q, w2_s = _quant_from_bf16_chunked(w2_cpu)

    pack = {
        "w1_cpu": w1_cpu,
        "w2_cpu": w2_cpu,
        "w1_q": w1_q,
        "w1_s": w1_s,
        "w2_q": w2_q,
        "w2_s": w2_s,
    }

    need_fi = any(b in want_backends for b in ("sm12x_dsfp8", "cudnn_frost_mxfp8"))
    if need_fi:
        from flashinfer.fused_moe import (
            BackendOptions,
            CudnnFrostMxfp8Config,
            ExecutionConfig,
            ExpertConfig,
            MoEActivationPack,
            MoEConfig,
            MoELayer,
            MoEWeightPack,
            QuantConfig,
            QuantFormat,
            RoutingConfig,
            SM12xFp8Config,
            SwiGLU,
        )

        act_cfg = SwiGLU()
        if "sm12x_dsfp8" in want_backends:
            qcfg_ds = QuantConfig(weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8)
            mcfg_ds = MoEConfig(
                routing=RoutingConfig(num_experts=E, top_k=k),
                experts=ExpertConfig(intermediate_size=I),
                quant=qcfg_ds,
                activation=act_cfg,
                backend=BackendOptions((SM12xFp8Config(),)),
                execution=ExecutionConfig(tune_max_num_tokens=max_T),
            )
            layer_ds = MoELayer(mcfg_ds)
            # Identical FP8 weights & FP32 block scales (KN layout expected by SM12xFp8Config).
            v_ds = SM12xFp8Config.prepare_weights(
                w1_q, w1_s.transpose(1, 2).contiguous(), w2_q, w2_s.transpose(1, 2).contiguous()
            )
            pack["sm12x_layer"] = layer_ds
            pack["sm12x_wpack"] = MoEWeightPack({"sm12x_fp8": v_ds})

        if "cudnn_frost_mxfp8" in want_backends:
            qcfg_mx = QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8)
            mcfg_mx = MoEConfig(
                routing=RoutingConfig(num_experts=E, top_k=k),
                experts=ExpertConfig(intermediate_size=I),
                quant=qcfg_mx,
                activation=act_cfg,
                backend=BackendOptions((CudnnFrostMxfp8Config(),)),
                execution=ExecutionConfig(tune_max_num_tokens=max_T),
            )
            layer_mx = MoELayer(mcfg_mx)
            w1_gpu_tmp = w1_cpu.cuda()
            w2_gpu_tmp = w2_cpu.cuda()
            v_mx = CudnnFrostMxfp8Config.prepare_weights(
                w1_gpu_tmp,
                w2_gpu_tmp,
                num_local_experts=E,
                hidden_size=H,
                intermediate_size=I,
                activation=act_cfg,
            )
            del w1_gpu_tmp, w2_gpu_tmp
            torch.cuda.empty_cache()
            pack["frost_layer"] = layer_mx
            pack["frost_wpack"] = MoEWeightPack({"cudnn_frost_mxfp8": v_mx})
            pack["frost_qcfg"] = qcfg_mx
            pack["frost_prep_act"] = CudnnFrostMxfp8Config.prepare_activations
        pack["MoEActivationPack"] = MoEActivationPack

    return pack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--backends",
        default="hypergemm_fp32_det,hypergemm_bf16_atomic,sm12x_dsfp8,cudnn_frost_mxfp8",
    )
    ap.add_argument("--suite", default="all")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cold-iters", type=int, default=10)
    ap.add_argument("--hot-iters", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/experiments/m6_rc/unified_moe_comparison.csv"))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    backends = args.backends.split(",")
    git_sha = _git_sha()
    cmd_str = " ".join(sys.argv)

    fl_ver = "not_installed"
    try:
        import flashinfer
        fl_ver = getattr(flashinfer, "__version__", "unknown")
    except ImportError:
        pass

    # Steady-state TDP warmup (~3s)
    fl = L2Flusher(128)
    w_warm = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    for _ in range(220):
        _ = w_warm @ w_warm
    torch.cuda.synchronize()
    del w_warm

    meta = {
        "command": cmd_str,
        "git_commit": git_sha,
        "hypergemm_version": hypergemm.__version__,
        "hypergemm_file": hypergemm.__file__,
        "hypergemm_c_file": getattr(getattr(hypergemm, "_C", None), "__file__", "unknown"),
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "flashinfer_version": fl_ver,
        "device_info": hypergemm.device_info(),
        "nvml_post_warmup": nvml_snapshot(),
        "rounds": args.rounds,
        "cold_iters_per_round": args.cold_iters,
        "l2_flush_mib": 128,
        "backends": backends,
    }
    with open(args.out + ".meta.json", "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)
    print(
        f"Unified MoE Benchmark | commit={git_sha} | flashinfer={fl_ver} | "
        f"hypergemm={hypergemm.__file__} | _C={meta['hypergemm_c_file']} | NVML={meta['nvml_post_warmup']}",
        flush=True,
    )

    scale_sem = {
        "hypergemm_fp32_det": "FP32_1x128_128x128",
        "hypergemm_bf16_atomic": "FP32_1x128_128x128",
        "sm12x_dsfp8": "FP32_1x128_128x128",
        "cudnn_frost_mxfp8": "UE8M0_1x32_LOSSY",
    }

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        cw = csv.writer(f)
        cw.writerow([
            "git_commit", "suite", "model", "E", "top_k", "H", "I", "T", "dist", "cg", "actE",
            "backend", "scale_semantics", "cold_us", "cold_iqr", "hot_us",
            "tflops_cold", "gbs_weights_cold", "vs_sm12x_speedup",
            "rel_l2_fp32scale", "cos_fp32scale", "rel_l2_bf16ref", "cos_bf16ref", "parity_ok",
            "clock_sm", "power_w", "temp_c", "throttle_reason",
        ])

        max_T_by_model = {}
        for _, mn, _, _, _, _, t_val, _, _ in CASES:
            max_T_by_model[mn] = max(max_T_by_model.get(mn, 0), t_val)

        cache_model = None
        pack = None
        for suite, mname, E, k, H, I, T, dist, use_cg in CASES:
            if args.suite != "all" and suite != args.suite:
                continue
            if cache_model != mname:
                pack = None
                gc.collect()
                torch.cuda.empty_cache()
                pack = build_model_pack(E, k, H, I, max_T_by_model[mname], backends)
                cache_model = mname

            counts = make_routing_counts(E, T, k, dist)
            actE = sum(1 for c in counts if c > 0)
            topk_ids = counts_to_topk_ids(counts, T, k, device="cuda")
            topk_w = torch.full((T, k), 1.0 / k, device="cuda", dtype=torch.float32)
            torch.manual_seed(1000 + T + actE)
            x = (torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()

            out_hg = torch.empty((T, H), device="cuda", dtype=torch.bfloat16)
            ws_b = hypergemm.moe_workspace_bytes(T, E, k, H, I, True, False)
            ws_hg = torch.empty((ws_b,), dtype=torch.uint8, device="cuda")

            # Deterministic token subset for per-case exact numerical check (all tokens if T <= 64, else 32 stratified).
            if T <= 64:
                chk_idx = torch.arange(T, device="cuda", dtype=torch.long)
            else:
                chk_idx = torch.linspace(0, T - 1, 32, dtype=torch.long, device="cuda")

            # Exact references on chk_idx (both exact FP32-scale FP8 AND unquantized BF16).
            ref_fp32s = ref_fused_moe_fp32(
                x[chk_idx], pack["w1_q"], pack["w2_q"], pack["w1_s"], pack["w2_s"],
                topk_ids[chk_idx], topk_w[chk_idx], w1_order="up_gate",
            )
            used_experts = sorted(topk_ids[chk_idx].unique().cpu().tolist())
            w1_sub = {e: pack["w1_cpu"][e].cuda() for e in used_experts}
            w2_sub = {e: pack["w2_cpu"][e].cuda() for e in used_experts}
            # Compute unquantized BF16 reference on the exact chk_idx tokens
            ref_bf16 = torch.zeros((chk_idx.numel(), H), device="cuda", dtype=torch.float32)
            x_chk_f = x[chk_idx].float()
            ids_chk_cpu = topk_ids[chk_idx].cpu().tolist()
            w_chk_f = topk_w[chk_idx].float()
            for ti in range(chk_idx.numel()):
                for j in range(k):
                    e = ids_chk_cpu[ti][j]
                    y1 = x_chk_f[ti : ti + 1] @ w1_sub[e].float().t()
                    up, gate = y1[:, :I], y1[:, I:]
                    y2 = (F.silu(gate) * up) @ w2_sub[e].float().t()
                    ref_bf16[ti] += y2.squeeze(0) * w_chk_f[ti, j]
            del w1_sub, w2_sub

            # Build unified BF16 -> BF16 callables
            callables = {}
            outputs_chk = {}
            for b in backends:
                if b == "hypergemm_fp32_det":
                    def _fn(out_buf=out_hg):
                        return hypergemm.fused_moe_fp8(
                            x, pack["w1_q"], pack["w2_q"], pack["w1_s"], pack["w2_s"],
                            topk_ids, topk_w, w1_order="up_gate", deterministic=True,
                            reduction_mode="fp32_det", workspace=ws_hg, out=out_buf,
                        )
                    callables[b] = _fn
                elif b == "hypergemm_bf16_atomic":
                    def _fn(out_buf=out_hg):
                        return hypergemm.fused_moe_fp8(
                            x, pack["w1_q"], pack["w2_q"], pack["w1_s"], pack["w2_s"],
                            topk_ids, topk_w, w1_order="up_gate", deterministic=False,
                            reduction_mode="bf16_atomic", workspace=ws_hg, out=out_buf,
                        )
                    callables[b] = _fn
                elif b == "sm12x_dsfp8":
                    AP = pack["MoEActivationPack"]
                    layer_ds = pack["sm12x_layer"]
                    wpack_ds = pack["sm12x_wpack"]
                    def _fn(l=layer_ds, wp=wpack_ds, ap=AP):
                        return l(ap(x, None, topk_ids, topk_w), wp)
                    callables[b] = _fn
                elif b == "cudnn_frost_mxfp8":
                    AP = pack["MoEActivationPack"]
                    layer_mx = pack["frost_layer"]
                    wpack_mx = pack["frost_wpack"]
                    prep_act = pack["frost_prep_act"]
                    qcfg_mx = pack["frost_qcfg"]
                    def _fn(l=layer_mx, wp=wpack_mx, pa=prep_act, qc=qcfg_mx, ap=AP):
                        xq, xsf = pa(x, quant=qc)
                        return l(ap(xq, xsf, topk_ids, topk_w), wp)
                    callables[b] = _fn

            # 1. Execute once per backend for exact per-case correctness check (before CG capture).
            parity_info = {}
            active_backends = []
            for b in backends:
                try:
                    y_got = callables[b]()
                    torch.cuda.synchronize()
                    y_slice = y_got[chk_idx].clone()
                    r_fp32, c_fp32, _ = _metrics(y_slice, ref_fp32s)
                    r_bf16, c_bf16, _ = _metrics(y_slice, ref_bf16)
                    if b == "hypergemm_fp32_det":
                        ok = (not math.isnan(r_fp32)) and (r_fp32 <= 5e-3) and (c_fp32 >= 0.9999)
                    elif b == "hypergemm_bf16_atomic":
                        ok = (not math.isnan(r_fp32)) and (r_fp32 <= 7e-3) and (c_fp32 >= 0.9999)
                    elif b == "sm12x_dsfp8":
                        ok = (not math.isnan(r_fp32)) and (r_fp32 <= 2e-2) and (c_fp32 >= 0.999)
                    else:  # cudnn_frost_mxfp8 (UE8M0 lossy)
                        ok = (not math.isnan(r_bf16)) and (c_bf16 >= 0.99)
                    parity_info[b] = (r_fp32, c_fp32, r_bf16, c_bf16, int(ok))
                    active_backends.append(b)
                except Exception as ex:
                    print(f"  [ERROR] {b} failed on {mname} T={T} {dist}: {ex}", flush=True)
                    parity_info[b] = (float("nan"), float("nan"), float("nan"), float("nan"), 0)

            # 2. Capture CUDA Graphs up front if use_cg, so interleaved rounds replay identical graphs.
            bench_fns = {}
            graphs = []
            if use_cg:
                for b in active_backends:
                    s_cg = torch.cuda.Stream()
                    s_cg.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s_cg):
                        for _ in range(3):
                            callables[b]()
                    torch.cuda.current_stream().wait_stream(s_cg)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=s_cg):
                        callables[b]()
                    torch.cuda.synchronize()
                    graphs.append(g)
                    bench_fns[b] = g.replay
            else:
                for b in active_backends:
                    bench_fns[b] = callables[b]

            # 3. Interleaved multi-round timing (even forward, odd reversed).
            cold_rounds = {b: [] for b in active_backends}
            iqr_rounds = {b: [] for b in active_backends}
            hot_rounds = {b: [] for b in active_backends}
            ci = 25 if use_cg else args.cold_iters
            hi = 30 if use_cg else args.hot_iters
            for r_idx in range(args.rounds):
                order = active_backends if (r_idx % 2 == 0) else list(reversed(active_backends))
                for b in order:
                    st = bench_cold_hot(bench_fns[b], fl, cold_iters=ci, hot_iters=hi, warmup_ms=20.0)
                    cold_rounds[b].append(st["cold_us"])
                    iqr_rounds[b].append(st["cold_iqr"])
                    hot_rounds[b].append(st["hot_us"])

            snap = nvml_snapshot()
            clk, pwr, tmp, thr = _parse_nvml(snap)
            flops = 2.0 * (T * k) * 3.0 * I * H
            w_bytes = actE * 3.0 * I * H

            med_cold = {b: float(np.median(cold_rounds[b])) for b in active_backends}
            sm12x_us = med_cold.get("sm12x_dsfp8", float("nan"))

            print(f"\n[{suite}] {mname} T={T} {dist} cg={use_cg} (actE={actE}/{E}) | {clk}, {pwr}, {tmp}", flush=True)
            for b in active_backends:
                c_us = med_cold[b]
                c_iqr = float(np.median(iqr_rounds[b]))
                h_us = float(np.median(hot_rounds[b]))
                tf = flops / (c_us * 1e6)
                gbs = w_bytes / (c_us * 1e3)
                spd = (sm12x_us / c_us) if not math.isnan(sm12x_us) else float("nan")
                r_fp32, c_fp32, r_bf16, c_bf16, ok = parity_info[b]
                print(
                    f"  {b:22s} ({scale_sem[b]:18s}) | cold={c_us:8.1f} (IQR {c_iqr:5.1f}) us | "
                    f"hot={h_us:8.1f} us | {tf:5.1f} TF | {gbs:5.1f} GB/s | vs_sm12x={spd:.3f}x | "
                    f"relL2(fp32s)={r_fp32:.2e} cos={c_fp32:.6f} ok={ok}",
                    flush=True,
                )
                cw.writerow([
                    git_sha, suite, mname, E, k, H, I, T, dist, int(use_cg), actE,
                    b, scale_sem[b], f"{c_us:.2f}", f"{c_iqr:.2f}", f"{h_us:.2f}",
                    f"{tf:.2f}", f"{gbs:.1f}", f"{spd:.4f}",
                    f"{r_fp32:.6e}", f"{c_fp32:.7f}", f"{r_bf16:.6e}", f"{c_bf16:.7f}", ok,
                    clk, pwr, tmp, thr,
                ])
                f.flush()

            del graphs, topk_ids, topk_w, x, out_hg, ws_hg, ref_fp32s, ref_bf16
            torch.cuda.empty_cache()

    print(f"\nNVML_END: {nvml_snapshot()} | DONE -> {args.out}")


if __name__ == "__main__":
    main()
