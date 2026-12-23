#!/usr/bin/env python3
"""M8.1 Task 1: Forensic replay of M7 raw quality/tf_*.json and greedy_*.json.

Uses the exact p95 algorithm from benchmarks/e2e_vllm_verify.py:
  p95_idx = min(n - 1, int(math.ceil(0.95 * n)) - 1)
Checks raw token_ids, logprob extraction, position offsets, and dumps full
context for the three pinned anomalous cases plus normal control positions.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional


def verifier_stats(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None, "gt_0_5": 0}
    s = sorted(vals)
    p95_idx = min(n - 1, int(math.ceil(0.95 * n)) - 1)
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return {
        "n": n,
        "mean": sum(s) / n,
        "median": med,
        "p95": s[p95_idx],
        "p95_idx": p95_idx,
        "max": s[-1],
        "gt_0_5": sum(1 for x in s if x > 0.5),
        "gt_1_0": sum(1 for x in s if x > 1.0),
    }


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def decode_id(tok: Any, tid: int) -> str:
    if tok is None:
        return f"<tid:{tid}>"
    return repr(tok.decode([tid]))


def extract_pair_records(
    ref_tf: List[Dict[str, Any]],
    cand_tf: List[Dict[str, Any]],
    ref_greedy: List[Dict[str, Any]],
) -> Dict[str, Any]:
    integrity_errors: List[str] = []
    all_diffs: List[float] = []
    no_pos1_diffs: List[float] = []
    prompt_diffs: List[float] = []
    prompt_no_pos1_diffs: List[float] = []
    gen_diffs: List[float] = []
    pos1_diffs: List[float] = []
    per_pos: List[Dict[str, Any]] = []

    assert len(ref_tf) == len(cand_tf) == len(ref_greedy)
    for si, (rr, cr, gr) in enumerate(zip(ref_tf, cand_tf, ref_greedy)):
        r_toks = list(rr["token_ids"])
        c_toks = list(cr["token_ids"])
        exp_toks = list(gr["prompt_token_ids"]) + list(gr["token_ids"])
        plen = len(gr["prompt_token_ids"])
        if r_toks != c_toks:
            integrity_errors.append(f"seq {si}: ref token_ids != cand token_ids")
        if r_toks != exp_toks:
            integrity_errors.append(f"seq {si}: tf token_ids != greedy prompt+gen")
        if rr["logprobs"][0] is not None or cr["logprobs"][0] is not None:
            integrity_errors.append(f"seq {si}: pos=0 logprob unexpectedly non-None")
        if len(rr["logprobs"]) != len(r_toks) or len(cr["logprobs"]) != len(c_toks):
            integrity_errors.append(f"seq {si}: logprob length mismatch")

        for pos in range(1, len(r_toks)):
            rl = rr["logprobs"][pos]
            cl = cr["logprobs"][pos]
            if rl is None or cl is None:
                integrity_errors.append(f"seq {si} pos {pos}: missing logprob")
                continue
            d = abs(float(rl) - float(cl))
            all_diffs.append(d)
            is_prompt = pos < plen
            if pos == 1:
                pos1_diffs.append(d)
            else:
                no_pos1_diffs.append(d)
            if is_prompt:
                prompt_diffs.append(d)
                if pos != 1:
                    prompt_no_pos1_diffs.append(d)
            else:
                gen_diffs.append(d)
            per_pos.append(
                {
                    "seq": si,
                    "pos": pos,
                    "plen": plen,
                    "is_prompt": is_prompt,
                    "prev_tid": r_toks[pos - 1],
                    "target_tid": r_toks[pos],
                    "ref_logprob": float(rl),
                    "cand_logprob": float(cl),
                    "signed_diff_cand_minus_ref": float(cl) - float(rl),
                    "abs_diff": d,
                }
            )

    return {
        "integrity_errors": integrity_errors,
        "all_576": verifier_stats(all_diffs),
        "drop_pos1_572": verifier_stats(no_pos1_diffs),
        "only_pos1_4": verifier_stats(pos1_diffs),
        "prompt_all_64": verifier_stats(prompt_diffs),
        "prompt_drop_pos1_60": verifier_stats(prompt_no_pos1_diffs),
        "gen_only_512": verifier_stats(gen_diffs),
        "top_15_outliers": sorted(per_pos, key=lambda x: -x["abs_diff"])[:15],
        "per_pos": per_pos,
    }


def pin_context(
    seq_idx: int,
    pos: int,
    ref_name: str,
    tf_map: Dict[str, List[Dict[str, Any]]],
    greedy_map: Dict[str, List[Dict[str, Any]]],
    tok: Any,
) -> Dict[str, Any]:
    ref_row = tf_map[ref_name][seq_idx]
    toks = ref_row["token_ids"]
    plen = len(greedy_map[ref_name][seq_idx]["prompt_token_ids"])
    prefix_ids = toks[:pos]
    target_id = toks[pos]
    ctx_window_start = max(0, pos - 8)
    window = []
    for p in range(ctx_window_start, min(len(toks), pos + 3)):
        entry: Dict[str, Any] = {
            "pos": p,
            "is_prompt": p < plen,
            "tid": toks[p],
            "tok_str": decode_id(tok, toks[p]),
        }
        for name, rows in tf_map.items():
            if p < len(rows[seq_idx]["token_ids"]) and rows[seq_idx]["token_ids"][: p + 1] == toks[: p + 1]:
                entry[f"lp_{name}"] = rows[seq_idx]["logprobs"][p]
        window.append(entry)

    lps_at_pos = {}
    for name, rows in tf_map.items():
        if pos < len(rows[seq_idx]["token_ids"]) and rows[seq_idx]["token_ids"][: pos + 1] == toks[: pos + 1]:
            lps_at_pos[name] = rows[seq_idx]["logprobs"][pos]

    return {
        "seq": seq_idx,
        "pos": pos,
        "ref_sequence_owner": ref_name,
        "prompt_len": plen,
        "seq_len": len(toks),
        "is_prompt_pos": pos < plen,
        "predictor_pos": pos - 1,
        "predictor_tid": toks[pos - 1],
        "predictor_tok_str": decode_id(tok, toks[pos - 1]),
        "target_tid": target_id,
        "target_tok_str": decode_id(tok, target_id),
        "prefix_ids": prefix_ids,
        "prefix_text": tok.decode(prefix_ids) if tok is not None else None,
        "logprobs_for_target_tid": lps_at_pos,
        "note": "Logprob is strictly for the specified target_tid (NOT top-1 argmax score).",
        "local_window": window,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality-dir", default=os.environ.get("HYPERGEMM_M7_QUALITY_DIR", ""))
    ap.add_argument("--tokenizer-dir", default="")
    ap.add_argument("--out", default="docs/experiments/m8_1_rca/task1_m7_quality_replay.json")
    args = ap.parse_args()

    tok = None
    if args.tokenizer_dir and os.path.isdir(args.tokenizer_dir):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)

    q = args.quality_dir
    gA = load_json(f"{q}/greedy_A_native_auto.json")
    gB = load_json(f"{q}/greedy_B_triton.json")
    gC = load_json(f"{q}/greedy_C_fp32_det.json")
    gCb = load_json(f"{q}/greedy_C_bf16_atomic.json")

    tfA = load_json(f"{q}/tf_A_native_auto.json")
    tfB = load_json(f"{q}/tf_B_triton.json")
    tfCA = load_json(f"{q}/tf_C_fp32_det_vs_A.json")
    tfCB = load_json(f"{q}/tf_C_fp32_det_vs_B.json")
    tfCb = load_json(f"{q}/tf_C_bf16_atomic.json")

    parCA = load_json(f"{q}/parity_C_vs_A.json")
    parCB = load_json(f"{q}/parity_C_vs_B.json")
    parCb = load_json(f"{q}/parity_C_bf16_atomic.json")

    rep_CA = extract_pair_records(tfA, tfCA, gA)
    rep_CB = extract_pair_records(tfB, tfCB, gB)
    rep_CbB = extract_pair_records(tfB, tfCb, gB)
    rep_CbC = extract_pair_records(tfCB, tfCb, gB)

    # Verify exact match with official M7 parity JSONs
    def check_official(rep: Dict[str, Any], par: Dict[str, Any], tag: str) -> Dict[str, Any]:
        ptf = par["teacher_forcing"]
        a = rep["all_576"]
        ok = (
            a["n"] == ptf["n_compared"]
            and abs(a["mean"] - ptf["mean_abs_diff"]) < 1e-12
            and abs(a["p95"] - ptf["p95_abs_diff"]) < 1e-12
            and abs(a["max"] - ptf["max_abs_diff"]) < 1e-12
        )
        return {
            "tag": tag,
            "matches_official_parity_json": ok,
            "recomputed": a,
            "official": {
                "n": ptf["n_compared"],
                "mean": ptf["mean_abs_diff"],
                "p95": ptf["p95_abs_diff"],
                "max": ptf["max_abs_diff"],
            },
        }

    # Shared prefix A vs B (before first divergence, excluding pos=0)
    shared_ab_diffs = []
    shared_c_consistency_diffs = []
    shared_per_seq = []
    for si in range(4):
        ta, tb = tfA[si]["token_ids"], tfB[si]["token_ids"]
        common = 0
        for a_id, b_id in zip(ta, tb):
            if a_id == b_id:
                common += 1
            else:
                break
        shared_per_seq.append({"seq": si, "common_total_len": common, "comparable_excl_pos0": max(0, common - 1)})
        for pos in range(1, common):
            shared_ab_diffs.append(abs(float(tfA[si]["logprobs"][pos]) - float(tfB[si]["logprobs"][pos])))
            shared_c_consistency_diffs.append(abs(float(tfCA[si]["logprobs"][pos]) - float(tfCB[si]["logprobs"][pos])))

    tf_map_all = {"A": tfA, "B": tfB, "C_onA": tfCA, "C_onB": tfCB, "C_bf16_onB": tfCb}
    greedy_map = {"A": gA, "B": gB, "C_onA": gA, "C_onB": gB, "C_bf16_onB": gB}

    pinned_cases = {
        "case1_seq0_pos1_A_B_C": pin_context(0, 1, "A", tf_map_all, greedy_map, tok),
        "case2_Bseq_seq1_pos137": pin_context(1, 137, "B", tf_map_all, greedy_map, tok),
        "case3_Aseq_seq3_pos78": pin_context(3, 78, "A", tf_map_all, greedy_map, tok),
        "control_seq0_pos2_normal": pin_context(0, 2, "A", tf_map_all, greedy_map, tok),
        "control_Bseq_seq1_pos50_normal": pin_context(1, 50, "B", tf_map_all, greedy_map, tok),
        "control_Aseq_seq3_pos50_normal": pin_context(3, 50, "A", tf_map_all, greedy_map, tok),
    }

    # Check exact prompt pos=0..4 across all 4 seqs
    prompt_head = []
    for si in range(4):
        plen = len(gA[si]["prompt_token_ids"])
        rows_p = []
        for p in range(min(5, plen)):
            rows_p.append(
                {
                    "pos": p,
                    "tid": tfA[si]["token_ids"][p],
                    "tok_str": decode_id(tok, tfA[si]["token_ids"][p]),
                    "lp_A": tfA[si]["logprobs"][p],
                    "lp_B": tfB[si]["logprobs"][p],
                    "lp_C_onA": tfCA[si]["logprobs"][p],
                    "lp_C_onB": tfCB[si]["logprobs"][p],
                    "lp_C_bf16": tfCb[si]["logprobs"][p],
                }
            )
        prompt_head.append({"seq": si, "prompt_text": gA[si]["prompt"], "plen": plen, "head": rows_p})

    out = {
        "official_match_checks": [
            check_official(rep_CA, parCA, "C_vs_A"),
            check_official(rep_CB, parCB, "C_vs_B"),
            check_official(rep_CbB, parCb, "C_bf16_vs_B"),
        ],
        "C_vs_A": {k: v for k, v in rep_CA.items() if k != "per_pos"},
        "C_vs_B": {k: v for k, v in rep_CB.items() if k != "per_pos"},
        "C_bf16_vs_B": {k: v for k, v in rep_CbB.items() if k != "per_pos"},
        "C_bf16_vs_C_fp32": {k: v for k, v in rep_CbC.items() if k != "per_pos"},
        "shared_prefix_A_vs_B": {
            "per_seq": shared_per_seq,
            "A_vs_B": verifier_stats(shared_ab_diffs),
            "C_onA_vs_C_onB_exact_check": verifier_stats(shared_c_consistency_diffs),
        },
        "pinned_cases": pinned_cases,
        "prompt_head_all4": prompt_head,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== OFFICIAL PARITY MATCH CHECKS ===")
    for c in out["official_match_checks"]:
        print(f"  {c['tag']:12s}: match={c['matches_official_parity_json']} | mean={c['recomputed']['mean']:.5f} p95={c['recomputed']['p95']:.5f} max={c['recomputed']['max']:.5f}")

    print("\n=== POSITION-GROUPED DIAGNOSTICS (VERIFIER CEIL P95) ===")
    for label, d in [("C vs A", out["C_vs_A"]), ("C vs B", out["C_vs_B"]), ("C_bf16 vs B", out["C_bf16_vs_B"]), ("C_bf16 vs C_fp32", out["C_bf16_vs_C_fp32"])]:
        print(f"\n  [{label}] integrity_errors={d['integrity_errors']}")
        for grp in ("all_576", "drop_pos1_572", "only_pos1_4", "prompt_all_64", "prompt_drop_pos1_60", "gen_only_512"):
            s = d[grp]
            print(f"    {grp:22s}: n={s['n']:3d} mean={s['mean']:.5f} med={s['median']:.5f} p95={s['p95']:.5f} max={s['max']:.5f} (>0.5:{s['gt_0_5']})")

    sab = out["shared_prefix_A_vs_B"]
    print(f"\n=== SHARED PREFIX (n={sab['A_vs_B']['n']}) ===")
    print(f"  A vs B: mean={sab['A_vs_B']['mean']:.5f} p95={sab['A_vs_B']['p95']:.5f} max={sab['A_vs_B']['max']:.5f}")
    print(f"  C(onA) vs C(onB): max={sab['C_onA_vs_C_onB_exact_check']['max']:.12e}")

    print("\n=== PINNED CASES ===")
    for k, v in pinned_cases.items():
        print(f"  [{k}] seq={v['seq']} pos={v['pos']} (plen={v['prompt_len']}) prev={v['predictor_tid']}({v['predictor_tok_str']}) -> target={v['target_tid']}({v['target_tok_str']}) | lps={v['logprobs_for_target_tid']}")


if __name__ == "__main__":
    main()
