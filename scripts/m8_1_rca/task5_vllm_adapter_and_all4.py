#!/usr/bin/env python3
"""M8.1 Supplemental Verification:
1. Verify real vLLM FusedMoEFactory (HyperGemmFusedMoEExperts) vs direct
   hypergemm.fused_moe_fp8 across all T boundaries (1..580) on real Layer-0 weights
   (checks vLLM workspace_shapes, activation chunking, TopKWeightAndReduceNoOP).
2. Save structured JSON for all 4 M7 prompts' pos=0 massive-activation evolution
   across real Layers 0..5 (Ref_Unquant vs C_det vs B_triton vs A_deepgemm, both
   default UE8M0=ON and E8M0=0).
"""
from __future__ import annotations

import json
import os
import sys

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


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot-dir", default=os.environ.get("HYPERGEMM_QWEN3_SNAPSHOT_DIR", ""))
    ap.add_argument("--quality-dir", default=os.environ.get("HYPERGEMM_M7_QUALITY_DIR", ""))
    args = ap.parse_args()
    snap = args.snapshot_dir
    qual = args.quality_dir
    if not snap or not qual:
        raise SystemExit("Pass --snapshot-dir and --quality-dir (or set HYPERGEMM_QWEN3_SNAPSHOT_DIR / HYPERGEMM_M7_QUALITY_DIR)")
    cfg = json.load(open(f"{snap}/config.json"))
    gA = json.load(open(f"{qual}/greedy_A_native_auto.json"))
    device = torch.device("cuda:0")
    E, top_k, H, I = 128, 8, 2048, 768

    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    # Part 1: Real vLLM adapter across T boundaries on Layer 0
    adapter_sweep = []
    with safe_open(f"{snap}/model-00001-of-00007.safetensors", framework="pt", device="cpu") as sf:
        w1_raw, w2_raw, w1s_raw, w2s_raw, _ = load_raw_layer_experts(sf, 0, E, device)
        moe_c, re_c, vcfg_c, info_c = build_and_load_real_vllm_layer(
            sf, 0, "hypergemm", cfg, device, reduction_mode="fp32_det", deterministic=True
        )
        info_c.pop("_pre_tensors", None)

        print("=== PART 1: REAL vLLM HyperGemmFusedMoEExperts vs DIRECT hypergemm.fused_moe_fp8 ACROSS T ===")
        for T in [1, 16, 37, 127, 128, 129, 271, 272, 527, 528, 580]:
            g = torch.Generator(device=device).manual_seed(5000 + T)
            x = (torch.randn((T, H), generator=g, device=device, dtype=torch.float32) * 0.8).to(torch.bfloat16)
            scores = torch.randn((T, E), generator=g, device=device, dtype=torch.float32)
            tv, ti = torch.topk(scores, k=top_k, dim=-1)
            wts = torch.softmax(tv, dim=-1).to(torch.float32)
            ids = ti.to(torch.int32)

            y_direct = hypergemm.fused_moe_fp8(
                x, w1_raw, w2_raw, w1s_raw, w2s_raw, ids, wts,
                w1_order="gate_up", do_finalize=True, deterministic=True, reduction_mode="fp32_det",
            )
            with set_current_vllm_config(vcfg_c), set_forward_context(None, vcfg_c):
                y_vllm = re_c.quant_method.apply(re_c, x, wts, ids, None, None)
            torch.cuda.synchronize()
            bit_eq = bool(torch.equal(y_vllm, y_direct))
            m = row_metrics(y_vllm, y_direct)
            adapter_sweep.append({"T": T, "bitwise_equal": bit_eq, "metrics": m})
            print(f"  T={T:4d}: vllm_C vs direct_HG bitwise_equal={bit_eq} rel_l2={m['rel_l2']:.3e} max_abs={m['max_abs']:.3e}")

        del moe_c, re_c, w1_raw, w2_raw, w1s_raw, w2s_raw
        torch.cuda.empty_cache()

        # Part 2: All 4 M7 prompts pos=0 across Layers 0..5 (default SM120 UE8M0=ON)
        embed_w = sf.get_tensor("model.embed_tokens.weight")
        p0_ids = [int(r["prompt_token_ids"][0]) for r in gA]
        h0 = embed_w[torch.tensor(p0_ids, dtype=torch.long)].to(device=device, dtype=torch.bfloat16)
        streams = {k: h0.clone() for k in ("Ref_Unquant", "Ref_FP32_BlockFP8", "C_det", "B_triton", "A_deepgemm")}
        pos0_layers = []

        print("\n=== PART 2: ALL 4 M7 PROMPTS pos=0 EVOLUTION ACROSS LAYERS 0..5 (DEFAULT UE8M0=ON) ===")
        for l in range(6):
            pres = {k: [reconstruct_layer_pre_moe(sf, l, streams[k][s_i:s_i+1], cfg, device) for s_i in range(4)] for k in streams}
            w1, w2, w1s, w2s, _ = load_raw_layer_experts(sf, l, E, device)
            for ref_key, use_unq in [("Ref_Unquant", True), ("Ref_FP32_BlockFP8", False)]:
                xr = torch.cat([p["x_moe_in"] for p in pres[ref_key]], dim=0)
                idsr = torch.cat([p["topk_ids"] for p in pres[ref_key]], dim=0)
                wtsr = torch.cat([p["topk_weights"] for p in pres[ref_key]], dim=0)
                resr = torch.cat([p["residual_post_attn"] for p in pres[ref_key]], dim=0)
                rf = fp64_moe_ref_selected_rows(xr, w1, w2, w1s, w2s, idsr, wtsr, [0, 1, 2, 3])
                yr = rf["out_unquant_fp64"] if use_unq else rf["out_quant_bf16"]
                streams[ref_key] = (resr.float() + yr.float()).to(torch.bfloat16)
            del w1, w2, w1s, w2s
            torch.cuda.empty_cache()

            for k, bk, rm, dt in [("C_det", "hypergemm", "fp32_det", True), ("B_triton", "triton", None, None), ("A_deepgemm", "auto", None, None)]:
                moe, re_mod, vcfg, _ = build_and_load_real_vllm_layer(sf, l, bk, cfg, device, reduction_mode=rm, deterministic=dt)
                xk = torch.cat([p["x_moe_in"] for p in pres[k]], dim=0)
                idsk = torch.cat([p["topk_ids"] for p in pres[k]], dim=0)
                wtsk = torch.cat([p["topk_weights"] for p in pres[k]], dim=0)
                resk = torch.cat([p["residual_post_attn"] for p in pres[k]], dim=0)
                with set_current_vllm_config(vcfg), set_forward_context(None, vcfg):
                    yk = re_mod.quant_method.apply(re_mod, xk, wtsk, idsk, None, None)
                streams[k] = (resk.float() + yk.float()).to(torch.bfloat16)
                del moe, re_mod
                torch.cuda.empty_cache()

            per_seq = []
            for s_i in range(4):
                per_seq.append({
                    "seq": s_i,
                    "pos0_tid": p0_ids[s_i],
                    "absmax": {k: float(streams[k][s_i].abs().max().item()) for k in streams},
                    "rel_l2_vs_Ref_Unquant": {k: row_metrics(streams[k][s_i], streams["Ref_Unquant"][s_i])["rel_l2"] for k in ("Ref_FP32_BlockFP8", "C_det", "B_triton", "A_deepgemm")},
                    "rel_l2_vs_Ref_FP32_BlockFP8": {k: row_metrics(streams[k][s_i], streams["Ref_FP32_BlockFP8"][s_i])["rel_l2"] for k in ("C_det", "B_triton", "A_deepgemm")},
                    "margin_8_9_Ref_Unquant": float(pres["Ref_Unquant"][s_i]["margin_8_vs_9_logit"][0]),
                    "top8_overlap_vs_Ref_Unquant": {
                        k: len(set(pres[k][s_i]["topk_ids"][0].tolist()) & set(pres["Ref_Unquant"][s_i]["topk_ids"][0].tolist()))
                        for k in ("Ref_FP32_BlockFP8", "C_det", "B_triton", "A_deepgemm")
                    },
                })
            pos0_layers.append({"layer": l, "per_seq": per_seq})

    out_path = "docs/experiments/m8_1_rca/task5_vllm_adapter_T_and_all4_pos0.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"vllm_adapter_T_sweep": adapter_sweep, "all4_prompts_pos0_L0_5": pos0_layers}, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
