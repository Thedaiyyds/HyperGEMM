#!/usr/bin/env python3
"""M8.1 Non-Paying Cloud Minimal Tensor Capture Script (DO NOT launch paid GPU automatically).

Purpose:
  Close the remaining 48-layer gap identified in M8.1 local RCA (Layers 6..47 + lm_head).
  Captures ONLY the minimal tensors needed to settle the 48-layer full-model ground truth:
    1. Run Qwen/Qwen3-30B-A3B-FP8 @ d206ba732169f29bb77fbf80fc2c4b81d4d30782 on the 3 pinned
       M7 cases (seq=0 prompt [0..13], B-seq seq=1 [0..137], A-seq seq=3 [0..78]) under:
         - A_native_auto (unpatched venv_native, default UE8M0=ON)
         - B_triton_ue8m0 (default SM120 UE8M0=ON)
         - B_triton_fp32scale (VLLM_USE_DEEP_GEMM_E8M0=0 -> exact FP32 act & weight scales!)
         - C_hypergemm_fp32_det (exact FP32 scales)
         - (optional) unquantized BF16/FP32 weight-dequantized single-pass reference
    2. Hook MoE layers [0, 1, 2, 3, 23, 47] and final model.norm / lm_head to dump ONLY
       the target positions' hidden_states, MoE outputs, topk_ids, topk_weights, top-9 router
       logits, and top-16 / target-token final logprobs (~< 5 MB total!).
    3. Compare C_hypergemm_fp32_det directly against B_triton_fp32scale (VLLM_USE_DEEP_GEMM_E8M0=0)
       using benchmarks/e2e_vllm_verify.py unmodified thresholds.

Usage (only when a >=48 GB SM120 GPU is available):
  VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_DEEP_GEMM_E8M0=0 \
    python scripts/m8_1_rca/cloud_capture_minimal_tensors.py \
      --backend triton --tag B_triton_fp32scale --out /tmp/capture_B_fp32scale.pt
  VLLM_ENABLE_V1_MULTIPROCESSING=0 \
    python scripts/m8_1_rca/cloud_capture_minimal_tensors.py \
      --backend hypergemm --tag C_hypergemm_fp32_det --out /tmp/capture_C_fp32_det.pt
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

import torch


CAPTURE_LAYERS = [0, 1, 2, 3, 23, 47]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B-FP8")
    ap.add_argument("--revision", default="d206ba732169f29bb77fbf80fc2c4b81d4d30782")
    ap.add_argument("--backend", choices=["auto", "triton", "hypergemm"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--task1-json", default="docs/experiments/m8_1_rca/task1_m7_quality_replay.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1") != "0":
        raise RuntimeError("Set VLLM_ENABLE_V1_MULTIPROCESSING=0 so forward hooks run in-process.")

    t1 = json.load(open(args.task1_json, "r", encoding="utf-8"))
    cases = {
        "case1_seq0_pos1": {
            "token_ids": t1["pinned_cases"]["case1_seq0_pos1_A_B_C"]["prefix_ids"]
            + [t1["pinned_cases"]["case1_seq0_pos1_A_B_C"]["target_tid"]],
            "watch_pos": 0,  # predicts pos=1 (target 20772)
            "target_pos": 1,
        },
        "case2_Bseq_seq1_pos137": {
            "token_ids": t1["pinned_cases"]["case2_Bseq_seq1_pos137"]["prefix_ids"]
            + [t1["pinned_cases"]["case2_Bseq_seq1_pos137"]["target_tid"]],
            "watch_pos": 136,  # predicts pos=137 (target 5486)
            "target_pos": 137,
        },
        "case3_Aseq_seq3_pos78": {
            "token_ids": t1["pinned_cases"]["case3_Aseq_seq3_pos78"]["prefix_ids"]
            + [t1["pinned_cases"]["case3_Aseq_seq3_pos78"]["target_tid"]],
            "watch_pos": 77,  # predicts pos=78 (target 13998)
            "target_pos": 78,
        },
    }

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    kwargs: Dict[str, Any] = {
        "model": args.model,
        "revision": args.revision,
        "tensor_parallel_size": 1,
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.85,
        "enforce_eager": True,  # Disable CUDA graphs so Python forward hooks fire cleanly
        "enable_prefix_caching": False,
        "seed": 0,
    }
    if args.backend != "auto":
        kwargs["moe_backend"] = args.backend

    llm = LLM(**kwargs)
    # Locate in-process model via EngineCore worker
    worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker
    model = worker.model_runner.model

    active_watch: Dict[str, Any] = {"pos": None, "records": {}}
    handles = []

    def make_hook(layer_idx: int):
        def _hook(mod, inp, out):
            pos = active_watch["pos"]
            if pos is None:
                return
            x = inp[0]
            if x.dim() == 2 and pos < x.shape[0]:
                h_in = x[pos].detach().cpu()
                h_out = (out[0] if isinstance(out, tuple) else out)[pos].detach().cpu()
                # Also compute router logits for exact top-9 margin at this layer
                with torch.no_grad():
                    g_w = mod.gate.weight
                    rl = torch.nn.functional.linear(x[pos : pos + 1].float(), g_w.float())[0]
                    t9v, t9i = torch.topk(rl, k=9)
                active_watch["records"][f"layer_{layer_idx}"] = {
                    "moe_in": h_in,
                    "moe_out": h_out,
                    "top9_logits": t9v.cpu(),
                    "top9_ids": t9i.cpu(),
                }
        return _hook

    for l_idx in CAPTURE_LAYERS:
        h = model.model.layers[l_idx].mlp.register_forward_hook(make_hook(l_idx))
        handles.append(h)

    captured: Dict[str, Any] = {
        "tag": args.tag,
        "backend": args.backend,
        "model": args.model,
        "revision": args.revision,
        "vllm_use_deep_gemm_e8m0": os.environ.get("VLLM_USE_DEEP_GEMM_E8M0", "<unset>"),
        "capture_layers": CAPTURE_LAYERS,
        "cases": {},
    }

    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=16, seed=0)
    try:
        for cname, cinfo in cases.items():
            active_watch["pos"] = cinfo["watch_pos"]
            active_watch["records"] = {}
            outs = llm.generate([TokensPrompt(prompt_token_ids=cinfo["token_ids"])], sp, use_tqdm=False)
            plps = outs[0].prompt_logprobs
            tpos = cinfo["target_pos"]
            tid = cinfo["token_ids"][tpos]
            entry = plps[tpos] if (plps and tpos < len(plps)) else None
            target_lp = None
            top_lps = {}
            if isinstance(entry, dict):
                if tid in entry:
                    target_lp = float(entry[tid].logprob)
                for k_id, lp_obj in entry.items():
                    top_lps[int(k_id)] = float(lp_obj.logprob)
            captured["cases"][cname] = {
                "watch_pos": cinfo["watch_pos"],
                "target_pos": tpos,
                "target_tid": tid,
                "target_logprob": target_lp,
                "top_logprobs": top_lps,
                "layers": dict(active_watch["records"]),
            }
    finally:
        for h in handles:
            h.remove()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(captured, args.out)
    print(f"Captured minimal tensors -> {args.out}")


if __name__ == "__main__":
    main()
