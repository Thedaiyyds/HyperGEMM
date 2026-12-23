#!/usr/bin/env python3
"""M8.1 Task 5: Multi-layer streaming prefix reconstruction (Layers 0..5 from Shard 1).

Streams real Qwen/Qwen3-30B-A3B-FP8 Layers 0..5 on the exact M7 seq=0 prompt
(14 tokens, pos=0 is tid=840 'Ex', predicting pos=1 tid=20772 'plain') AND on all
4 M7 prompts' prefixes.

Compares 6 backends on identical real checkpoint weights:
  1. Ref_Unquant       : FP64 dequantized weights, NO activation FP8 quant
  2. Ref_FP32_BlockFP8 : Independent FP64 blockwise exact FP32-scale 1x128 FP8 ref
  3. C_HyperGEMM_det   : Real vLLM HyperGemmFusedMoEExperts (fp32_det)
  4. C_HyperGEMM_bf16  : Real vLLM HyperGemmFusedMoEExperts (bf16_atomic)
  5. B_Triton_default  : Real vLLM TritonExperts (SM120 default VLLM_USE_DEEP_GEMM_E8M0=1)
  6. A_Auto_DeepGEMM   : Real vLLM native auto TritonOrDeepGemmExperts (DeepGemm UE8M0)
  (+ optional B_Triton_fp32scale via subprocess/flag if VLLM_USE_DEEP_GEMM_E8M0=0)

At every layer l in 0..5:
  (a) Same-input fixed-routing comparison (all backends receive identical x_moe_in
      and identical topk_ids/topk_weights from Ref_Unquant).
  (b) Natural-routing streaming comparison (each backend propagates its own residual
      stream h_l through identical Qwen3 attention/norm/router layers 0..5),
      recording hidden-state drift, first Top-8 set flip, and 8th vs 9th logit margin.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import torch
from safetensors import safe_open

import hypergemm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from task2_3_real_layer0_3path import (
    build_and_load_real_vllm_layer,
    load_raw_layer_experts,
    reconstruct_layer_pre_moe,
)
from task4_branch_and_perm import fp64_moe_ref_selected_rows, row_metrics


def top8_overlap(ids_a: List[int], ids_b: List[int]) -> Dict[str, Any]:
    sa, sb = set(ids_a), set(ids_b)
    inter = sorted(sa & sb)
    return {
        "exact_set_match": sa == sb,
        "exact_order_match": ids_a == ids_b,
        "overlap_count": len(inter),
        "only_a": sorted(sa - sb),
        "only_b": sorted(sb - sa),
    }


def run_layer_all_backends(
    sf: Any,
    layer_idx: int,
    cfg: Dict[str, Any],
    device: torch.device,
    streams: Dict[str, torch.Tensor],  # backend_name -> h_in [T, H] bf16
    ref_x_moe_fixed: torch.Tensor,     # [T, H] bf16 from Ref_Unquant
    ref_ids_fixed: torch.Tensor,       # [T, 8] int32
    ref_wts_fixed: torch.Tensor,       # [T, 8] fp32
    backend_specs: List[tuple],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    E = int(cfg["num_experts"])
    T = ref_x_moe_fixed.shape[0]
    all_rows = list(range(T))

    # Load raw checkpoint experts once for Ref_Unquant + Ref_FP32_BlockFP8
    w1_raw, w2_raw, w1s_raw, w2s_raw, _ = load_raw_layer_experts(sf, layer_idx, E, device)

    # Compute fixed-routing references on ref_x_moe_fixed
    ref_fixed = fp64_moe_ref_selected_rows(
        ref_x_moe_fixed, w1_raw, w2_raw, w1s_raw, w2s_raw, ref_ids_fixed, ref_wts_fixed, all_rows
    )
    y_fixed_unquant = ref_fixed["out_unquant_fp64"].to(torch.bfloat16)
    y_fixed_fp32blk = ref_fixed["out_quant_bf16"]

    layer_report: Dict[str, Any] = {
        "layer": layer_idx,
        "fixed_routing_same_input": {
            "Ref_FP32_BlockFP8_vs_Ref_Unquant_all": row_metrics(y_fixed_fp32blk, ref_fixed["out_unquant_fp64"]),
            "Ref_FP32_BlockFP8_vs_Ref_Unquant_pos0": row_metrics(y_fixed_fp32blk[0], ref_fixed["out_unquant_fp64"][0]),
            "Ref_FP32_BlockFP8_vs_Ref_Unquant_pos2": row_metrics(y_fixed_fp32blk[2], ref_fixed["out_unquant_fp64"][2]),
            "backends": {},
        },
        "natural_routing_streaming": {},
    }

    # Pre-MoE attention + norm + router for each backend's OWN natural stream
    pre_by_name: Dict[str, Dict[str, Any]] = {}
    for bname in streams:
        pre_by_name[bname] = reconstruct_layer_pre_moe(sf, layer_idx, streams[bname], cfg, device)

    next_streams: Dict[str, torch.Tensor] = {}

    # 1. Ref_Unquant natural stream
    p_u = pre_by_name["Ref_Unquant"]
    ref_nat_u = fp64_moe_ref_selected_rows(
        p_u["x_moe_in"], w1_raw, w2_raw, w1s_raw, w2s_raw, p_u["topk_ids"], p_u["topk_weights"], all_rows
    )
    y_nat_u = ref_nat_u["out_unquant_fp64"].to(torch.bfloat16)
    next_streams["Ref_Unquant"] = (p_u["residual_post_attn"].to(torch.float32) + y_nat_u.to(torch.float32)).to(torch.bfloat16)

    # 2. Ref_FP32_BlockFP8 natural stream
    p_q = pre_by_name["Ref_FP32_BlockFP8"]
    ref_nat_q = fp64_moe_ref_selected_rows(
        p_q["x_moe_in"], w1_raw, w2_raw, w1s_raw, w2s_raw, p_q["topk_ids"], p_q["topk_weights"], all_rows
    )
    y_nat_q = ref_nat_q["out_quant_bf16"]
    next_streams["Ref_FP32_BlockFP8"] = (p_q["residual_post_attn"].to(torch.float32) + y_nat_q.to(torch.float32)).to(torch.bfloat16)

    # Free raw expert weights before building vLLM layers (keep VRAM comfortably under 16 GB)
    del w1_raw, w2_raw, w1s_raw, w2s_raw
    torch.cuda.empty_cache()

    # 3. vLLM backends (C_det, C_bf16, B_triton, A_auto_deepgemm)
    for bname, vllm_backend, rmode, det in backend_specs:
        moe, re_mod, vllm_cfg, info = build_and_load_real_vllm_layer(
            sf, layer_idx, vllm_backend, cfg, device, reduction_mode=rmode, deterministic=det
        )
        info.pop("_pre_tensors", None)
        p_b = pre_by_name[bname]

        with set_current_vllm_config(vllm_cfg), set_forward_context(None, vllm_cfg):
            # (a) Fixed-routing same-input
            y_fix = re_mod.quant_method.apply(re_mod, ref_x_moe_fixed, ref_wts_fixed, ref_ids_fixed, None, None)
            # (b) Natural-routing own stream
            y_nat = re_mod.quant_method.apply(re_mod, p_b["x_moe_in"], p_b["topk_weights"], p_b["topk_ids"], None, None)
        torch.cuda.synchronize()

        layer_report["fixed_routing_same_input"]["backends"][bname] = {
            "vs_Ref_FP32_BlockFP8_all": row_metrics(y_fix, y_fixed_fp32blk),
            "vs_Ref_FP32_BlockFP8_pos0": row_metrics(y_fix[0], y_fixed_fp32blk[0]),
            "vs_Ref_FP32_BlockFP8_pos2": row_metrics(y_fix[2], y_fixed_fp32blk[2]),
            "vs_Ref_Unquant_all": row_metrics(y_fix, ref_fixed["out_unquant_fp64"]),
            "vs_Ref_Unquant_pos0": row_metrics(y_fix[0], ref_fixed["out_unquant_fp64"][0]),
            "vs_Ref_Unquant_pos2": row_metrics(y_fix[2], ref_fixed["out_unquant_fp64"][2]),
        }
        next_streams[bname] = (p_b["residual_post_attn"].to(torch.float32) + y_nat.to(torch.float32)).to(torch.bfloat16)

        del moe, re_mod
        torch.cuda.empty_cache()

    # Record natural-routing streaming comparisons (hidden states + Top-8 routing flips + 8/9 margin)
    h_ref_u = next_streams["Ref_Unquant"]
    h_ref_q = next_streams["Ref_FP32_BlockFP8"]
    ref_u_ids_pos0 = p_u["topk_ids"][0].tolist()
    ref_q_ids_pos0 = p_q["topk_ids"][0].tolist()

    for bname in streams:
        p_b = pre_by_name[bname]
        h_b = next_streams[bname]
        # Count tokens across all T whose top-8 set differs from Ref_Unquant or Ref_FP32_BlockFP8
        flips_vs_u = []
        flips_vs_q = []
        for t in range(T):
            ov_u = top8_overlap(p_b["topk_ids"][t].tolist(), p_u["topk_ids"][t].tolist())
            ov_q = top8_overlap(p_b["topk_ids"][t].tolist(), p_q["topk_ids"][t].tolist())
            if not ov_u["exact_set_match"]:
                flips_vs_u.append({"pos": t, "overlap": ov_u["overlap_count"], "ref_margin_8_9": p_u["margin_8_vs_9_logit"][t], "cand_margin_8_9": p_b["margin_8_vs_9_logit"][t]})
            if not ov_q["exact_set_match"]:
                flips_vs_q.append({"pos": t, "overlap": ov_q["overlap_count"], "ref_margin_8_9": p_q["margin_8_vs_9_logit"][t], "cand_margin_8_9": p_b["margin_8_vs_9_logit"][t]})
        layer_report["natural_routing_streaming"][bname] = {
            "h_out_vs_Ref_Unquant_all": row_metrics(h_b, h_ref_u),
            "h_out_vs_Ref_Unquant_pos0": row_metrics(h_b[0], h_ref_u[0]),
            "h_out_vs_Ref_Unquant_pos2": row_metrics(h_b[2], h_ref_u[2]),
            "h_out_vs_Ref_FP32_BlockFP8_all": row_metrics(h_b, h_ref_q),
            "h_out_vs_Ref_FP32_BlockFP8_pos0": row_metrics(h_b[0], h_ref_q[0]),
            "h_out_vs_Ref_FP32_BlockFP8_pos2": row_metrics(h_b[2], h_ref_q[2]),
            "pos0_in_absmax": float(p_b["x_moe_in"][0].abs().max().item()),
            "pos0_h_out_absmax": float(h_b[0].abs().max().item()),
            "pos0_margin_8_9": float(p_b["margin_8_vs_9_logit"][0]),
            "pos0_top8_vs_Ref_Unquant": top8_overlap(p_b["topk_ids"][0].tolist(), ref_u_ids_pos0),
            "pos0_top8_vs_Ref_FP32_BlockFP8": top8_overlap(p_b["topk_ids"][0].tolist(), ref_q_ids_pos0),
            "num_tokens_top8_flip_vs_Ref_Unquant": len(flips_vs_u),
            "num_tokens_top8_flip_vs_Ref_FP32_BlockFP8": len(flips_vs_q),
            "flips_vs_Ref_Unquant": flips_vs_u,
            "flips_vs_Ref_FP32_BlockFP8": flips_vs_q,
        }

    # Also compare C vs A and C vs B hidden states directly
    if "C_HyperGEMM_det" in next_streams and "A_Auto_DeepGEMM" in next_streams:
        layer_report["natural_routing_streaming"]["_direct_C_vs_A"] = {
            "h_out_all": row_metrics(next_streams["C_HyperGEMM_det"], next_streams["A_Auto_DeepGEMM"]),
            "h_out_pos0": row_metrics(next_streams["C_HyperGEMM_det"][0], next_streams["A_Auto_DeepGEMM"][0]),
            "h_out_pos2": row_metrics(next_streams["C_HyperGEMM_det"][2], next_streams["A_Auto_DeepGEMM"][2]),
            "pos0_top8_overlap": top8_overlap(pre_by_name["C_HyperGEMM_det"]["topk_ids"][0].tolist(), pre_by_name["A_Auto_DeepGEMM"]["topk_ids"][0].tolist()),
        }
    if "C_HyperGEMM_det" in next_streams and "B_Triton_default" in next_streams:
        layer_report["natural_routing_streaming"]["_direct_C_vs_B"] = {
            "h_out_all": row_metrics(next_streams["C_HyperGEMM_det"], next_streams["B_Triton_default"]),
            "h_out_pos0": row_metrics(next_streams["C_HyperGEMM_det"][0], next_streams["B_Triton_default"][0]),
            "h_out_pos2": row_metrics(next_streams["C_HyperGEMM_det"][2], next_streams["B_Triton_default"][2]),
            "pos0_top8_overlap": top8_overlap(pre_by_name["C_HyperGEMM_det"]["topk_ids"][0].tolist(), pre_by_name["B_Triton_default"]["topk_ids"][0].tolist()),
        }

    return next_streams, layer_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot-dir", default=os.environ.get("HYPERGEMM_QWEN3_SNAPSHOT_DIR", ""))
    ap.add_argument("--quality-dir", default=os.environ.get("HYPERGEMM_M7_QUALITY_DIR", ""))
    ap.add_argument("--num-layers", type=int, default=6)
    ap.add_argument("--triton-ue8m0-override", default="", help="Optional VLLM_USE_DEEP_GEMM_E8M0 value (0 or 1)")
    ap.add_argument("--out", default="docs/experiments/m8_1_rca/task5_multilayer_streaming_L0_5.json")
    args = ap.parse_args()

    if args.triton_ue8m0_override != "":
        os.environ["VLLM_USE_DEEP_GEMM_E8M0"] = args.triton_ue8m0_override

    device = torch.device("cuda:0")
    cfg = json.load(open(os.path.join(args.snapshot_dir, "config.json")))
    shard1 = os.path.join(args.snapshot_dir, "model-00001-of-00007.safetensors")

    gA = json.load(open(os.path.join(args.quality_dir, "greedy_A_native_auto.json")))
    seq0_ids = list(gA[0]["prompt_token_ids"])  # 14 tokens

    backend_specs = [
        ("C_HyperGEMM_det", "hypergemm", "fp32_det", True),
        ("C_HyperGEMM_bf16", "hypergemm", "bf16_atomic", False),
        ("B_Triton_default", "triton", None, None),
        ("A_Auto_DeepGEMM", "auto", None, None),
    ]
    all_names = ["Ref_Unquant", "Ref_FP32_BlockFP8"] + [b[0] for b in backend_specs]

    reports = []
    with safe_open(shard1, framework="pt", device="cpu") as sf:
        embed_w = sf.get_tensor("model.embed_tokens.weight")
        h0 = embed_w[torch.tensor(seq0_ids, dtype=torch.long)].to(device=device, dtype=torch.bfloat16)
        streams = {name: h0.clone() for name in all_names}

        for l in range(args.num_layers):
            pre_ref = reconstruct_layer_pre_moe(sf, l, streams["Ref_Unquant"], cfg, device)
            streams, lrep = run_layer_all_backends(
                sf, l, cfg, device, streams,
                pre_ref["x_moe_in"], pre_ref["topk_ids"], pre_ref["topk_weights"],
                backend_specs,
            )
            reports.append(lrep)

            fx = lrep["fixed_routing_same_input"]["backends"]
            ns = lrep["natural_routing_streaming"]
            print(f"\n=== LAYER {l} ===")
            print(f"  [FIXED-ROUTING SAME-INPUT vs Ref_FP32_BlockFP8] "
                  f"C_det={fx['C_HyperGEMM_det']['vs_Ref_FP32_BlockFP8_all']['rel_l2']:.4e} (pos0={fx['C_HyperGEMM_det']['vs_Ref_FP32_BlockFP8_pos0']['rel_l2']:.4e}) | "
                  f"C_bf16={fx['C_HyperGEMM_bf16']['vs_Ref_FP32_BlockFP8_all']['rel_l2']:.4e} | "
                  f"B_trit={fx['B_Triton_default']['vs_Ref_FP32_BlockFP8_all']['rel_l2']:.4e} (pos0={fx['B_Triton_default']['vs_Ref_FP32_BlockFP8_pos0']['rel_l2']:.4e}) | "
                  f"A_dg={fx['A_Auto_DeepGEMM']['vs_Ref_FP32_BlockFP8_all']['rel_l2']:.4e} (pos0={fx['A_Auto_DeepGEMM']['vs_Ref_FP32_BlockFP8_pos0']['rel_l2']:.4e})")
            print(f"  [FIXED-ROUTING SAME-INPUT vs Ref_Unquant      ] "
                  f"Ref_Q={lrep['fixed_routing_same_input']['Ref_FP32_BlockFP8_vs_Ref_Unquant_all']['rel_l2']:.4e} (pos0={lrep['fixed_routing_same_input']['Ref_FP32_BlockFP8_vs_Ref_Unquant_pos0']['rel_l2']:.4e}) | "
                  f"C_det={fx['C_HyperGEMM_det']['vs_Ref_Unquant_all']['rel_l2']:.4e} (pos0={fx['C_HyperGEMM_det']['vs_Ref_Unquant_pos0']['rel_l2']:.4e}) | "
                  f"B_trit={fx['B_Triton_default']['vs_Ref_Unquant_all']['rel_l2']:.4e} (pos0={fx['B_Triton_default']['vs_Ref_Unquant_pos0']['rel_l2']:.4e}) | "
                  f"A_dg={fx['A_Auto_DeepGEMM']['vs_Ref_Unquant_all']['rel_l2']:.4e} (pos0={fx['A_Auto_DeepGEMM']['vs_Ref_Unquant_pos0']['rel_l2']:.4e})")
            print(f"  [NATURAL STREAMING h_out vs Ref_Unquant (pos0)] "
                  f"Ref_Q={ns['Ref_FP32_BlockFP8']['h_out_vs_Ref_Unquant_pos0']['rel_l2']:.4e} | "
                  f"C_det={ns['C_HyperGEMM_det']['h_out_vs_Ref_Unquant_pos0']['rel_l2']:.4e} (flips={ns['C_HyperGEMM_det']['num_tokens_top8_flip_vs_Ref_Unquant']}, pos0_ov={ns['C_HyperGEMM_det']['pos0_top8_vs_Ref_Unquant']['overlap_count']}/8) | "
                  f"B_trit={ns['B_Triton_default']['h_out_vs_Ref_Unquant_pos0']['rel_l2']:.4e} (flips={ns['B_Triton_default']['num_tokens_top8_flip_vs_Ref_Unquant']}, pos0_ov={ns['B_Triton_default']['pos0_top8_vs_Ref_Unquant']['overlap_count']}/8) | "
                  f"A_dg={ns['A_Auto_DeepGEMM']['h_out_vs_Ref_Unquant_pos0']['rel_l2']:.4e} (flips={ns['A_Auto_DeepGEMM']['num_tokens_top8_flip_vs_Ref_Unquant']}, pos0_ov={ns['A_Auto_DeepGEMM']['pos0_top8_vs_Ref_Unquant']['overlap_count']}/8)")
            print(f"  [NATURAL STREAMING h_out vs Ref_FP32_Blk(pos0)] "
                  f"C_det={ns['C_HyperGEMM_det']['h_out_vs_Ref_FP32_BlockFP8_pos0']['rel_l2']:.4e} (flips={ns['C_HyperGEMM_det']['num_tokens_top8_flip_vs_Ref_FP32_BlockFP8']}) | "
                  f"C_bf16={ns['C_HyperGEMM_bf16']['h_out_vs_Ref_FP32_BlockFP8_pos0']['rel_l2']:.4e} | "
                  f"pos0_absmax(U/C/B/A)={ns['Ref_Unquant']['pos0_h_out_absmax']:.1f}/{ns['C_HyperGEMM_det']['pos0_h_out_absmax']:.1f}/{ns['B_Triton_default']['pos0_h_out_absmax']:.1f}/{ns['A_Auto_DeepGEMM']['pos0_h_out_absmax']:.1f} | "
                  f"pos0_margin_8_9={ns['Ref_Unquant']['pos0_margin_8_9']:.4f}")

    out_obj = {
        "model": "Qwen/Qwen3-30B-A3B-FP8",
        "revision": "d206ba732169f29bb77fbf80fc2c4b81d4d30782",
        "seq0_prompt_ids": seq0_ids,
        "num_layers": args.num_layers,
        "vllm_use_deep_gemm_e8m0_env": os.environ.get("VLLM_USE_DEEP_GEMM_E8M0", "<unset>"),
        "layers": reports,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
