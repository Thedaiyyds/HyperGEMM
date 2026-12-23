#!/usr/bin/env python3
"""M8.2 Final RMSNorm + lm_head Logits, Target Logprob, KL Divergence, Top-k & M7 Cloud Parity Analyzer.

Loads final 48-layer hidden states from Pass 1 (E8M0=1) and Pass 2 (E8M0=0), applies the exact
unquantized checkpoint `model.norm.weight` and `lm_head.weight` (from Shard 7) identically to
all backends, and computes:
  1. Final logits diff stats, target-token logprobs, full-vocab KL(P_ref || P_cand) & KL(P_cand || P_ref),
     Top-1 argmax match, Top-5 / Top-10 / Top-16 overlap, and target token rank for:
       - Case 1 (A_seq0 pos=1), Case 2 (B_seq1 pos=137), Case 3 (A_seq3 pos=78)
       - All 4 original M7 prompts (pos=1 and full prompt positions)
       - All 576 A-sequence positions and all 576 B-sequence positions (exact M7 verifier p95 formula!)
  2. Direct comparison against real cloud M7 vLLM outputs (A, B, C_fp32_det, C_bf16_atomic),
     explicitly separating local streaming reconstruction from cloud vLLM execution.
  3. Fixed-routing 48L vs Natural-routing 48L decomposition (quantifying pure numerical drift vs
     multi-layer Top-8 routing-flip amplification).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "m8_1_rca"))
from task2_3_real_layer0_3path import rms_norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_full_48layer_validation import ShardedSafetensorsReader


def exact_verifier_p95(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))
    return float(s[idx])


def summarize_diffs(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0, "gt_0.5": 0, "gt_1.0": 0}
    s = sorted(vals)
    n = len(s)
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return {
        "n": n,
        "mean": float(sum(s) / n),
        "median": float(med),
        "p95": exact_verifier_p95(s),
        "max": float(s[-1]),
        "gt_0.5": int(sum(1 for x in s if x > 0.5)),
        "gt_1.0": int(sum(1 for x in s if x > 1.0)),
    }


def compute_logits_and_metrics_for_seq(
    h_by_backend: Dict[str, torch.Tensor],  # bname -> [L, H] bf16 on GPU
    token_ids: List[int],                   # [L]
    norm_w: torch.Tensor,                   # [H]
    lm_head_w: torch.Tensor,                # [V, H] fp32 or bf16
    eps: float,
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    """Compute exact FP32 logits & log_softmax for every backend on one sequence [L]."""
    L = len(token_ids)
    # Predictor positions 0..L-2 predict target token_ids[1..L-1]
    targets = torch.tensor(token_ids[1:], dtype=torch.long, device=device)  # [L-1]
    out: Dict[str, Dict[str, Any]] = {}
    for bname, h in h_by_backend.items():
        h_norm = rms_norm(h[:-1].to(device), norm_w, eps)  # [L-1, H] bf16
        # Compute lm_head in FP32 to eliminate any head-precision confounder
        logits = F.linear(h_norm.to(torch.float32), lm_head_w.to(torch.float32))  # [L-1, V]
        log_probs = F.log_softmax(logits, dim=-1)  # [L-1, V]
        probs = torch.exp(log_probs)
        target_lp = log_probs[torch.arange(L - 1, device=device), targets]  # [L-1]
        top16_lp, top16_idx = torch.topk(log_probs, k=16, dim=-1)
        # Rank of target token (0-indexed: 0 means argmax)
        target_ranks = (logits > logits[torch.arange(L - 1, device=device), targets].unsqueeze(1)).sum(dim=-1)
        out[bname] = {
            "logits": logits,           # [L-1, V] fp32 on GPU (freed after sequence!)
            "log_probs": log_probs,     # [L-1, V] fp32
            "probs": probs,             # [L-1, V] fp32
            "target_lp": target_lp.cpu().tolist(),          # len L-1, index i corresponds to pos=i+1!
            "top16_ids": top16_idx.cpu().tolist(),
            "top16_lp": top16_lp.cpu().tolist(),
            "target_ranks": target_ranks.cpu().tolist(),
        }
    return out


def pairwise_seq_metrics(
    ref: Dict[str, Any],
    cand: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute per-position |Δtarget_lp|, KL(P_ref||P_cand), KL(P_cand||P_ref), Top-k overlap, logit max/rel_l2."""
    # KL(P_ref || P_cand) = sum P_ref * (log P_ref - log P_cand)
    kl_fwd = (ref["probs"] * (ref["log_probs"] - cand["log_probs"])).sum(dim=-1).clamp(min=0.0).cpu().tolist()
    kl_rev = (cand["probs"] * (cand["log_probs"] - ref["log_probs"])).sum(dim=-1).clamp(min=0.0).cpu().tolist()
    logit_diff = cand["logits"] - ref["logits"]
    logit_max_abs = logit_diff.abs().amax(dim=-1).cpu().tolist()
    logit_rel_l2 = (
        torch.linalg.norm(logit_diff, dim=-1) / torch.linalg.norm(ref["logits"], dim=-1).clamp(min=1e-12)
    ).cpu().tolist()

    L_pred = len(kl_fwd)
    abs_dlp = [abs(cand["target_lp"][i] - ref["target_lp"][i]) for i in range(L_pred)]
    signed_dlp = [cand["target_lp"][i] - ref["target_lp"][i] for i in range(L_pred)]
    top1_match = [int(cand["top16_ids"][i][0] == ref["top16_ids"][i][0]) for i in range(L_pred)]
    top5_ov = [len(set(cand["top16_ids"][i][:5]) & set(ref["top16_ids"][i][:5])) / 5.0 for i in range(L_pred)]
    top10_ov = [len(set(cand["top16_ids"][i][:10]) & set(ref["top16_ids"][i][:10])) / 10.0 for i in range(L_pred)]
    top16_ov = [len(set(cand["top16_ids"][i][:16]) & set(ref["top16_ids"][i][:16])) / 16.0 for i in range(L_pred)]

    return {
        "abs_delta_target_lp": abs_dlp,
        "signed_delta_target_lp": signed_dlp,
        "kl_ref_to_cand": kl_fwd,
        "kl_cand_to_ref": kl_rev,
        "logit_max_abs": logit_max_abs,
        "logit_rel_l2": logit_rel_l2,
        "top1_match": top1_match,
        "top5_overlap": top5_ov,
        "top10_overlap": top10_ov,
        "top16_overlap": top16_ov,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot-dir", default=os.environ.get("HYPERGEMM_QWEN3_SNAPSHOT_DIR", ""))
    ap.add_argument("--quality-dir", default=os.environ.get("HYPERGEMM_M7_QUALITY_DIR", ""))
    ap.add_argument("--hidden-on", required=True)
    ap.add_argument("--hidden-off", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    cfg = json.load(open(os.path.join(args.snapshot_dir, "config.json")))
    eps = float(cfg["rms_norm_eps"])

    p_on = torch.load(args.hidden_on, map_location="cpu", weights_only=False)
    p_off = torch.load(args.hidden_off, map_location="cpu", weights_only=False)
    seq_meta = p_on["seq_meta"]

    # Load M7 cloud TF logprobs for direct side-by-side comparison
    tfA = json.load(open(os.path.join(args.quality_dir, "tf_A_native_auto.json")))
    tfB = json.load(open(os.path.join(args.quality_dir, "tf_B_triton.json")))
    tfCA = json.load(open(os.path.join(args.quality_dir, "tf_C_fp32_det_vs_A.json")))
    tfCB = json.load(open(os.path.join(args.quality_dir, "tf_C_fp32_det_vs_B.json")))
    tfCbf = json.load(open(os.path.join(args.quality_dir, "tf_C_bf16_atomic.json")))

    cloud_by_seq: Dict[str, Dict[str, List[Optional[float]]]] = {}
    for i in range(4):
        cloud_by_seq[f"A_seq{i}"] = {
            "cloud_A_native_auto": tfA[i]["logprobs"],
            "cloud_C_fp32_det": tfCA[i]["logprobs"],
        }
        cloud_by_seq[f"B_seq{i}"] = {
            "cloud_B_triton": tfB[i]["logprobs"],
            "cloud_C_fp32_det": tfCB[i]["logprobs"],
            "cloud_C_bf16_atomic": tfCbf[i]["logprobs"],
        }

    # Load exact model.norm + lm_head from Shard 7
    reader = ShardedSafetensorsReader(args.snapshot_dir, max_open_shards=2)
    norm_w = reader.get_tensor("model.norm.weight").to(device)
    lm_head_w = reader.get_tensor("lm_head.weight").to(device)  # [151936, 2048] bf16 (~622 MB)
    lm_head_info = {"shape": list(lm_head_w.shape), "dtype": str(lm_head_w.dtype), "norm_dtype": str(norm_w.dtype)}
    print(f"Loaded model.norm ({lm_head_info['norm_dtype']}) & lm_head {lm_head_info['shape']} ({lm_head_info['dtype']})", flush=True)

    backends = [
        "Ref_HighPrec",
        "Ref_BlockFP8",
        "C_HyperGEMM_fp32_det",
        "C_HyperGEMM_bf16_atomic",
        "B_Triton_UE8M0_ON",
        "B_Triton_UE8M0_OFF",
        "A_DeepGEMM_UE8M0_ON",
    ]
    # Key pairs to analyze
    pairs = [
        ("Ref_HighPrec", "Ref_BlockFP8"),
        ("Ref_HighPrec", "C_HyperGEMM_fp32_det"),
        ("Ref_HighPrec", "C_HyperGEMM_bf16_atomic"),
        ("Ref_HighPrec", "B_Triton_UE8M0_ON"),
        ("Ref_HighPrec", "B_Triton_UE8M0_OFF"),
        ("Ref_HighPrec", "A_DeepGEMM_UE8M0_ON"),
        ("Ref_BlockFP8", "C_HyperGEMM_fp32_det"),
        ("Ref_BlockFP8", "C_HyperGEMM_bf16_atomic"),
        ("Ref_BlockFP8", "B_Triton_UE8M0_ON"),
        ("Ref_BlockFP8", "B_Triton_UE8M0_OFF"),
        ("Ref_BlockFP8", "A_DeepGEMM_UE8M0_ON"),
        ("B_Triton_UE8M0_OFF", "C_HyperGEMM_fp32_det"),
        ("B_Triton_UE8M0_ON", "C_HyperGEMM_fp32_det"),
        ("A_DeepGEMM_UE8M0_ON", "C_HyperGEMM_fp32_det"),
        ("A_DeepGEMM_UE8M0_ON", "B_Triton_UE8M0_ON"),
        ("B_Triton_UE8M0_OFF", "B_Triton_UE8M0_ON"),
        ("C_HyperGEMM_fp32_det", "C_HyperGEMM_bf16_atomic"),
    ]

    pinned_specs = [
        ("case1_A_seq0_pos1", "A_seq0", 1),
        ("case2_B_seq1_pos137", "B_seq1", 137),
        ("case3_A_seq3_pos78", "A_seq3", 78),
        ("prompt1_A_seq1_pos1", "A_seq1", 1),
        ("prompt2_A_seq2_pos1", "A_seq2", 1),
        ("prompt3_A_seq3_pos1", "A_seq3", 1),
        ("ctrl_A_seq0_pos2", "A_seq0", 2),
        ("ctrl_B_seq1_pos50", "B_seq1", 50),
        ("ctrl_A_seq3_pos50", "A_seq3", 50),
    ]

    report: Dict[str, Any] = {
        "model": "Qwen/Qwen3-30B-A3B-FP8",
        "revision": "d206ba732169f29bb77fbf80fc2c4b81d4d30782",
        "num_layers": int(p_on["num_layers"]),
        "lm_head_info": lm_head_info,
        "backends": backends,
        "modes": {},
    }

    for mode in ["fixed_routing_48L", "natural_routing_48L"]:
        # Accumulators across A-seqs (576 pos), B-seqs (576 pos), prompt-only pos, pos==1, pos>=2
        agg: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
        for ref_b, cand_b in pairs:
            pkey = f"{cand_b}__vs__{ref_b}"
            agg[pkey] = {
                split: {m: [] for m in ["abs_dlp", "kl_fwd", "kl_rev", "top1", "top5", "top10", "top16", "logit_max", "logit_rel_l2"]}
                for split in ["A_all576", "A_no_pos1", "A_prompts", "A_pos1_4", "B_all576", "B_no_pos1"]
            }

        pinned_results: Dict[str, Any] = {}
        cloud_vs_local_summary: Dict[str, Dict[str, List[float]]] = {
            "local_A_DeepGEMM_vs_cloud_A": {"A_all576": [], "A_pos1_4": [], "A_no_pos1": []},
            "local_B_Triton_ON_vs_cloud_B": {"B_all576": [], "B_pos1_4": [], "B_no_pos1": []},
            "local_C_det_vs_cloud_C_onA": {"A_all576": [], "A_pos1_4": [], "A_no_pos1": []},
            "local_C_det_vs_cloud_C_onB": {"B_all576": [], "B_pos1_4": [], "B_no_pos1": []},
            "local_C_bf16_vs_cloud_C_bf16_onB": {"B_all576": [], "B_pos1_4": [], "B_no_pos1": []},
        }

        for s_i, meta in enumerate(seq_meta):
            sname = meta["name"]
            owner = meta["owner"]
            prompt_len = meta["prompt_len"]
            tids = meta["token_ids"]

            h_map: Dict[str, torch.Tensor] = {}
            for b in p_on[mode]:
                h_map[b] = p_on[mode][b][s_i]
            for b in p_off[mode]:
                h_map[b] = p_off[mode][b][s_i]

            seq_out = compute_logits_and_metrics_for_seq(h_map, tids, norm_w, lm_head_w, eps, device)

            # Pairwise metrics for this sequence
            pw_cache: Dict[str, Dict[str, Any]] = {}
            for ref_b, cand_b in pairs:
                pkey = f"{cand_b}__vs__{ref_b}"
                pw = pairwise_seq_metrics(seq_out[ref_b], seq_out[cand_b])
                pw_cache[pkey] = pw

                L_pred = len(pw["abs_delta_target_lp"])  # index i -> target position pos = i + 1
                for i in range(L_pred):
                    pos = i + 1
                    splits = []
                    if owner == "A":
                        splits.append("A_all576")
                        if pos == 1:
                            splits.append("A_pos1_4")
                        else:
                            splits.append("A_no_pos1")
                        if pos < prompt_len:
                            splits.append("A_prompts")
                    else:
                        splits.append("B_all576")
                        if pos >= 2:
                            splits.append("B_no_pos1")
                    for sp in splits:
                        d = agg[pkey][sp]
                        d["abs_dlp"].append(pw["abs_delta_target_lp"][i])
                        d["kl_fwd"].append(pw["kl_ref_to_cand"][i])
                        d["kl_rev"].append(pw["kl_cand_to_ref"][i])
                        d["top1"].append(float(pw["top1_match"][i]))
                        d["top5"].append(pw["top5_overlap"][i])
                        d["top10"].append(pw["top10_overlap"][i])
                        d["top16"].append(pw["top16_overlap"][i])
                        d["logit_max"].append(pw["logit_max_abs"][i])
                        d["logit_rel_l2"].append(pw["logit_rel_l2"][i])

            # Compare local streaming target logprobs against cloud M7 vLLM target logprobs
            cl = cloud_by_seq[sname]
            L_pred = len(tids) - 1
            for i in range(L_pred):
                pos = i + 1
                if owner == "A":
                    if cl["cloud_A_native_auto"][pos] is not None:
                        d_a = abs(seq_out["A_DeepGEMM_UE8M0_ON"]["target_lp"][i] - float(cl["cloud_A_native_auto"][pos]))
                        cloud_vs_local_summary["local_A_DeepGEMM_vs_cloud_A"]["A_all576"].append(d_a)
                        cloud_vs_local_summary["local_A_DeepGEMM_vs_cloud_A"]["A_pos1_4" if pos == 1 else "A_no_pos1"].append(d_a)
                    if cl["cloud_C_fp32_det"][pos] is not None:
                        d_c = abs(seq_out["C_HyperGEMM_fp32_det"]["target_lp"][i] - float(cl["cloud_C_fp32_det"][pos]))
                        cloud_vs_local_summary["local_C_det_vs_cloud_C_onA"]["A_all576"].append(d_c)
                        cloud_vs_local_summary["local_C_det_vs_cloud_C_onA"]["A_pos1_4" if pos == 1 else "A_no_pos1"].append(d_c)
                else:
                    if cl["cloud_B_triton"][pos] is not None:
                        d_b = abs(seq_out["B_Triton_UE8M0_ON"]["target_lp"][i] - float(cl["cloud_B_triton"][pos]))
                        cloud_vs_local_summary["local_B_Triton_ON_vs_cloud_B"]["B_all576"].append(d_b)
                        cloud_vs_local_summary["local_B_Triton_ON_vs_cloud_B"]["B_pos1_4" if pos == 1 else "B_no_pos1"].append(d_b)
                    if cl["cloud_C_fp32_det"][pos] is not None:
                        d_c = abs(seq_out["C_HyperGEMM_fp32_det"]["target_lp"][i] - float(cl["cloud_C_fp32_det"][pos]))
                        cloud_vs_local_summary["local_C_det_vs_cloud_C_onB"]["B_all576"].append(d_c)
                        cloud_vs_local_summary["local_C_det_vs_cloud_C_onB"]["B_pos1_4" if pos == 1 else "B_no_pos1"].append(d_c)
                    if cl["cloud_C_bf16_atomic"][pos] is not None:
                        d_bf = abs(seq_out["C_HyperGEMM_bf16_atomic"]["target_lp"][i] - float(cl["cloud_C_bf16_atomic"][pos]))
                        cloud_vs_local_summary["local_C_bf16_vs_cloud_C_bf16_onB"]["B_all576"].append(d_bf)
                        cloud_vs_local_summary["local_C_bf16_vs_cloud_C_bf16_onB"]["B_pos1_4" if pos == 1 else "B_no_pos1"].append(d_bf)

            # Extract pinned positions belonging to this sequence
            for label, psname, ppos in pinned_specs:
                if psname != sname:
                    continue
                idx = ppos - 1  # predictor position = ppos - 1
                per_backend = {}
                for b in backends:
                    per_backend[b] = {
                        "target_logprob": float(seq_out[b]["target_lp"][idx]),
                        "target_rank_0idx": int(seq_out[b]["target_ranks"][idx]),
                        "top1_id": int(seq_out[b]["top16_ids"][idx][0]),
                        "top1_lp": float(seq_out[b]["top16_lp"][idx][0]),
                        "top5_ids": seq_out[b]["top16_ids"][idx][:5],
                    }
                # Include cloud M7 reference logprobs for this exact position
                cloud_lp = {k: (None if v[ppos] is None else float(v[ppos])) for k, v in cl.items()}
                # Also if this position is on A/B shared prefix (e.g. pos=1 or case3), grab the other owner's cloud logprob if identical prefix
                pair_stats_at_pin = {}
                for ref_b, cand_b in pairs:
                    pkey = f"{cand_b}__vs__{ref_b}"
                    pw = pw_cache[pkey]
                    pair_stats_at_pin[pkey] = {
                        "abs_delta_target_lp": float(pw["abs_delta_target_lp"][idx]),
                        "signed_delta_target_lp": float(pw["signed_delta_target_lp"][idx]),
                        "kl_ref_to_cand": float(pw["kl_ref_to_cand"][idx]),
                        "kl_cand_to_ref": float(pw["kl_cand_to_ref"][idx]),
                        "logit_max_abs": float(pw["logit_max_abs"][idx]),
                        "logit_rel_l2": float(pw["logit_rel_l2"][idx]),
                        "top1_match": bool(pw["top1_match"][idx]),
                        "top5_overlap": float(pw["top5_overlap"][idx]),
                        "top10_overlap": float(pw["top10_overlap"][idx]),
                        "top16_overlap": float(pw["top16_overlap"][idx]),
                    }
                pinned_results[label] = {
                    "seq": sname,
                    "pos": ppos,
                    "predictor_pos": idx,
                    "predictor_tid": int(tids[idx]),
                    "target_tid": int(tids[ppos]),
                    "local_48L_backends": per_backend,
                    "cloud_M7_vllm_logprobs": cloud_lp,
                    "pairwise_at_pin": pair_stats_at_pin,
                }

            del seq_out
            torch.cuda.empty_cache()

        # Summarize aggregated tables
        summary_tables: Dict[str, Any] = {}
        for pkey, splits_dict in agg.items():
            summary_tables[pkey] = {}
            for sp, mdict in splits_dict.items():
                if not mdict["abs_dlp"]:
                    continue
                summary_tables[pkey][sp] = {
                    "target_logprob_abs_diff": summarize_diffs(mdict["abs_dlp"]),
                    "kl_ref_to_cand": summarize_diffs(mdict["kl_fwd"]),
                    "kl_cand_to_ref": summarize_diffs(mdict["kl_rev"]),
                    "logit_max_abs": summarize_diffs(mdict["logit_max"]),
                    "logit_rel_l2": summarize_diffs(mdict["logit_rel_l2"]),
                    "top1_agreement_rate": float(sum(mdict["top1"]) / len(mdict["top1"])),
                    "top5_overlap_mean": float(sum(mdict["top5"]) / len(mdict["top5"])),
                    "top10_overlap_mean": float(sum(mdict["top10"]) / len(mdict["top10"])),
                    "top16_overlap_mean": float(sum(mdict["top16"]) / len(mdict["top16"])),
                }

        cloud_summary_out = {
            k: {sp: summarize_diffs(v) for sp, v in sdict.items() if v}
            for k, sdict in cloud_vs_local_summary.items()
        }

        report["modes"][mode] = {
            "pinned_positions": pinned_results,
            "aggregate_pairwise": summary_tables,
            "local_streaming_vs_cloud_M7_vllm": cloud_summary_out,
        }

    reader.close()
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Concise console summary
    for mode in ["fixed_routing_48L", "natural_routing_48L"]:
        print(f"\n================ {mode} ================")
        for label in ["case1_A_seq0_pos1", "case2_B_seq1_pos137", "case3_A_seq3_pos78",
                      "prompt1_A_seq1_pos1", "prompt2_A_seq2_pos1", "prompt3_A_seq3_pos1"]:
            pr = report["modes"][mode]["pinned_positions"][label]
            lb = pr["local_48L_backends"]
            cl = pr["cloud_M7_vllm_logprobs"]
            print(f"  {label}:")
            print(f"    local target_lp: HighPrec={lb['Ref_HighPrec']['target_logprob']:.4f} | BlkFP8={lb['Ref_BlockFP8']['target_logprob']:.4f} | "
                  f"C_det={lb['C_HyperGEMM_fp32_det']['target_logprob']:.4f} | C_bf16={lb['C_HyperGEMM_bf16_atomic']['target_logprob']:.4f} | "
                  f"B_OFF={lb['B_Triton_UE8M0_OFF']['target_logprob']:.4f} | B_ON={lb['B_Triton_UE8M0_ON']['target_logprob']:.4f} | A_DG={lb['A_DeepGEMM_UE8M0_ON']['target_logprob']:.4f}")
            print(f"    cloud M7 target_lp: {cl}")
        print("  --- A_all576 summary vs Ref_HighPrec ---")
        for b in ["Ref_BlockFP8", "C_HyperGEMM_fp32_det", "C_HyperGEMM_bf16_atomic", "B_Triton_UE8M0_OFF", "B_Triton_UE8M0_ON", "A_DeepGEMM_UE8M0_ON"]:
            s = report["modes"][mode]["aggregate_pairwise"][f"{b}__vs__Ref_HighPrec"]["A_all576"]
            lp = s["target_logprob_abs_diff"]
            kl = s["kl_ref_to_cand"]
            print(f"    {b:25s}: |Δlp| mean={lp['mean']:.5f} p95={lp['p95']:.5f} max={lp['max']:.5f} | KL mean={kl['mean']:.5f} max={kl['max']:.5f} | top1={s['top1_agreement_rate']*100:.2f}% top10={s['top10_overlap_mean']*100:.2f}%")
        print("  --- Same-semantics & Cross-backend A_all576 ---")
        for pkey in ["C_HyperGEMM_fp32_det__vs__Ref_BlockFP8", "C_HyperGEMM_fp32_det__vs__B_Triton_UE8M0_OFF", "C_HyperGEMM_fp32_det__vs__B_Triton_UE8M0_ON", "C_HyperGEMM_fp32_det__vs__A_DeepGEMM_UE8M0_ON", "B_Triton_UE8M0_ON__vs__B_Triton_UE8M0_OFF"]:
            s = report["modes"][mode]["aggregate_pairwise"][pkey]["A_all576"]
            lp = s["target_logprob_abs_diff"]
            kl = s["kl_ref_to_cand"]
            print(f"    {pkey:45s}: |Δlp| mean={lp['mean']:.5f} p95={lp['p95']:.5f} max={lp['max']:.5f} | KL mean={kl['mean']:.5f} | top1={s['top1_agreement_rate']*100:.2f}%")

    print(f"\nSaved -> {args.out_json}")


if __name__ == "__main__":
    main()
