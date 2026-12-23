"""Strict end-to-end vLLM verification & parity checker for HyperGEMM (M6.1 hardened).

Closes every verifier leak identified in M6 external independent review:
  1. Empty or half-missing paired arguments (e.g. `--ref-ppl ppl.json --cand-ppl ""`) or
     zero-check invocations ALWAYS fail non-zero instead of silently skipping checks.
  2. Teacher-forcing verifies prompt/token_ids alignment, enforces per-sequence coverage
     (only position 0 is excluded as structurally non-comparable; both-None at pos >= 1
     fails instead of silently skipping), and guards generator output length against zip
     truncation.
  3. Hit-log validation checks `(reduction_mode, deterministic)` TOGETHER on EVERY record
     (rejecting contradictory multi-record logs), checks non-zero calls, optionally checks
     `run_id` and `stage` to prevent stale/cross-stage reuse, and supports `--expect-zero-hits`
     for baseline groups A (native auto) and B (triton).
  4. Validates `vllm bench serve` and `vllm bench throughput` JSON outputs (completed/failed
     request counts, token counts, finite TTFT/TPOT/throughput), not just process exit codes.
  5. Supports native `auto` backend (omitting `moe_backend`), records actual runtime backend /
     experts class / quant mode / package paths, and unifies greedy `--max-tokens` default = 128.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_PROMPTS = [
    "Explain the roofline model for GPU matrix multiplication in three sentences.",
    "Write a concise Python function implementing binary search on a sorted list.",
    "What is the difference between UE8M0 block scaling and FP32 block scaling in FP8 GEMM?",
    "Summarize the role of shared memory swizzling in avoiding Tensor Core bank conflicts.",
]


def _load_json_strict(path: Optional[str], label: str) -> Tuple[Optional[Any], List[str]]:
    if path is None or not str(path).strip():
        return None, [f"Missing or empty {label} path"]
    if not os.path.exists(path):
        return None, [f"{label} file does not exist: {path}"]
    if os.path.getsize(path) <= 0:
        return None, [f"{label} file is empty (0 bytes): {path}"]
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f), []
    except Exception as ex:
        return None, [f"Failed to parse {label} JSON ({path}): {ex}"]


def _load_prompts(prompts_file: Optional[str]) -> List[str]:
    if not prompts_file:
        return list(DEFAULT_PROMPTS)
    data, errs = _load_json_strict(prompts_file, "prompts_file")
    if errs:
        raise ValueError("; ".join(errs))
    if isinstance(data, dict) and "prompts" in data:
        data = data["prompts"]
    if not isinstance(data, list) or not data or not all(isinstance(x, str) and x.strip() for x in data):
        raise ValueError(f"prompts_file must be a non-empty list of non-empty strings: {prompts_file}")
    return list(data)


def compare_greedy(
    ref_rows: List[Dict[str, Any]],
    cand_rows: List[Dict[str, Any]],
    *,
    expected_prompts: Optional[List[str]] = None,
    min_exact_match_rate: float = 0.50,
    min_mean_prefix_ratio: float = 0.50,
    min_prompt_prefix_ratio: float = 0.15,
    max_length_mismatch_rate: float = 0.0,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    errors: List[str] = []
    if not isinstance(ref_rows, list) or not isinstance(cand_rows, list) or not ref_rows or not cand_rows:
        return False, {"total": 0}, ["Greedy input rows are empty or not lists"]
    if len(ref_rows) != len(cand_rows):
        return (
            False,
            {"ref_count": len(ref_rows), "cand_count": len(cand_rows)},
            [f"Prompt count mismatch: ref={len(ref_rows)} vs cand={len(cand_rows)}"],
        )
    if expected_prompts is not None and len(ref_rows) != len(expected_prompts):
        errors.append(
            f"Greedy row count {len(ref_rows)} != manifest prompt count {len(expected_prompts)}"
        )

    per_prompt = []
    exact_matches = 0
    len_mismatches = 0
    prefix_ratios: List[float] = []

    for idx, (r, c) in enumerate(zip(ref_rows, cand_rows)):
        if expected_prompts is not None and idx < len(expected_prompts):
            for tag, row in (("ref", r), ("cand", c)):
                if "prompt" in row and row["prompt"] != expected_prompts[idx]:
                    errors.append(f"Prompt {idx}: {tag} prompt text differs from manifest")
        if "prompt_token_ids" in r and "prompt_token_ids" in c:
            if list(r["prompt_token_ids"]) != list(c["prompt_token_ids"]):
                errors.append(f"Prompt {idx}: prompt_token_ids mismatch between ref and cand")

        r_ids = list(r.get("token_ids", []))
        c_ids = list(c.get("token_ids", []))
        lr, lc = len(r_ids), len(c_ids)
        if lr == 0 or lc == 0:
            errors.append(f"Prompt {idx}: empty token_ids (ref={lr}, cand={lc})")
        common = 0
        for k in range(min(lr, lc)):
            if r_ids[k] == c_ids[k]:
                common += 1
            else:
                break
        max_len = max(lr, lc, 1)
        exact = (lr == lc) and (common == lr) and (lr > 0)
        length_mismatch = lr != lc
        first_div = None if exact else common
        ratio = common / max_len

        if exact:
            exact_matches += 1
        if length_mismatch:
            len_mismatches += 1
        prefix_ratios.append(ratio)
        per_prompt.append(
            {
                "prompt_idx": idx,
                "len_ref": lr,
                "len_cand": lc,
                "length_mismatch": length_mismatch,
                "common_prefix_len": common,
                "first_divergence_idx": first_div,
                "prefix_ratio": ratio,
                "exact_match": exact,
            }
        )

    total = len(ref_rows)
    exact_rate = exact_matches / total
    len_mismatch_rate = len_mismatches / total
    mean_prefix = sum(prefix_ratios) / total
    min_prefix = min(prefix_ratios)

    if exact_rate < min_exact_match_rate:
        errors.append(
            f"Greedy exact match rate {exact_rate:.3f} ({exact_matches}/{total}) "
            f"< threshold {min_exact_match_rate:.3f}"
        )
    if mean_prefix < min_mean_prefix_ratio:
        errors.append(
            f"Greedy mean common-prefix ratio {mean_prefix:.3f} "
            f"< threshold {min_mean_prefix_ratio:.3f}"
        )
    if min_prefix < min_prompt_prefix_ratio:
        errors.append(
            f"Greedy min prompt common-prefix ratio {min_prefix:.3f} "
            f"< threshold {min_prompt_prefix_ratio:.3f}"
        )
    if len_mismatch_rate > max_length_mismatch_rate:
        errors.append(
            f"Greedy output length mismatch rate {len_mismatch_rate:.3f} "
            f"({len_mismatches}/{total}) > threshold {max_length_mismatch_rate:.3f}"
        )

    summary = {
        "total": total,
        "exact_matches": exact_matches,
        "exact_match_rate": exact_rate,
        "length_mismatches": len_mismatches,
        "length_mismatch_rate": len_mismatch_rate,
        "mean_prefix_ratio": mean_prefix,
        "min_prefix_ratio": min_prefix,
        "per_prompt": per_prompt,
    }
    return len(errors) == 0, summary, errors


def compare_teacher_forcing(
    ref_rows: List[Dict[str, Any]],
    cand_rows: List[Dict[str, Any]],
    *,
    ref_greedy_rows: Optional[List[Dict[str, Any]]] = None,
    max_mean_diff: float = 0.05,
    max_p95_diff: float = 0.15,
    max_abs_diff: float = 0.50,
    min_compared_tokens: int = 1,
    min_seq_coverage: float = 1.0,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    """Strict teacher-forcing logprob parity with per-sequence coverage enforcement.

    Only position 0 of each sequence (first token with no prior context) is excluded as
    structurally non-comparable. Every position `pos >= 1` MUST have finite logprobs in
    both ref and cand (unless `min_seq_coverage < 1.0` is explicitly requested).
    """
    errors: List[str] = []
    if not isinstance(ref_rows, list) or not isinstance(cand_rows, list) or not ref_rows or not cand_rows:
        return False, {"n_compared": 0}, ["Teacher-forcing input rows are empty or not lists"]
    if len(ref_rows) != len(cand_rows):
        return (
            False,
            {"ref_count": len(ref_rows), "cand_count": len(cand_rows)},
            [f"Teacher-forcing sequence count mismatch: ref={len(ref_rows)} vs cand={len(cand_rows)}"],
        )
    if ref_greedy_rows is not None and len(ref_rows) != len(ref_greedy_rows):
        errors.append(
            f"Teacher-forcing sequence count {len(ref_rows)} != ref_greedy count {len(ref_greedy_rows)}"
        )

    diffs: List[float] = []
    asym_missing = 0
    both_missing = 0
    total_expected = 0
    per_seq: List[Dict[str, Any]] = []

    for idx, (r, c) in enumerate(zip(ref_rows, cand_rows)):
        r_toks = list(r.get("token_ids", []))
        c_toks = list(c.get("token_ids", []))
        if r_toks != c_toks:
            errors.append(
                f"Teacher-forcing sequence {idx}: token_ids differ "
                f"(ref_len={len(r_toks)}, cand_len={len(c_toks)})"
            )
            continue
        if ref_greedy_rows is not None and idx < len(ref_greedy_rows):
            exp_seq = list(ref_greedy_rows[idx].get("prompt_token_ids", [])) + list(
                ref_greedy_rows[idx].get("token_ids", [])
            )
            if exp_seq and r_toks != exp_seq:
                errors.append(
                    f"Teacher-forcing sequence {idx}: token_ids do not match ref_greedy sequence "
                    f"(tf_len={len(r_toks)} vs greedy_len={len(exp_seq)})"
                )
        if len(r_toks) < 2:
            errors.append(f"Teacher-forcing sequence {idx}: too short (len={len(r_toks)} < 2)")
            continue

        r_lps = list(r.get("logprobs", []))
        c_lps = list(c.get("logprobs", []))
        if len(r_lps) != len(r_toks) or len(c_lps) != len(c_toks):
            errors.append(
                f"Teacher-forcing sequence {idx}: logprob length mismatch "
                f"(toks={len(r_toks)}, ref_lp={len(r_lps)}, cand_lp={len(c_lps)})"
            )
            continue

        seq_expected = len(r_toks) - 1  # Exclude ONLY position 0 (first token).
        total_expected += seq_expected
        seq_compared = 0
        seq_both_missing = 0
        seq_asym_missing = 0

        for pos in range(1, len(r_toks)):
            rl, cl = r_lps[pos], c_lps[pos]
            if rl is None and cl is None:
                seq_both_missing += 1
                both_missing += 1
                continue
            if (rl is None) != (cl is None):
                seq_asym_missing += 1
                asym_missing += 1
                continue
            try:
                rl_f, cl_f = float(rl), float(cl)
            except (TypeError, ValueError):
                errors.append(f"Teacher-forcing sequence {idx} pos {pos}: non-numeric logprob ({rl!r}, {cl!r})")
                continue
            if not (math.isfinite(rl_f) and math.isfinite(cl_f)):
                errors.append(
                    f"Teacher-forcing sequence {idx} pos {pos}: non-finite logprob ({rl_f}, {cl_f})"
                )
                continue
            diffs.append(abs(rl_f - cl_f))
            seq_compared += 1

        cov = seq_compared / max(seq_expected, 1)
        per_seq.append(
            {
                "seq_idx": idx,
                "seq_len": len(r_toks),
                "expected_comparable": seq_expected,
                "compared": seq_compared,
                "coverage": cov,
                "both_missing": seq_both_missing,
                "asym_missing": seq_asym_missing,
            }
        )
        if cov < min_seq_coverage:
            errors.append(
                f"Teacher-forcing sequence {idx}: coverage {cov:.4f} ({seq_compared}/{seq_expected}, "
                f"both_missing={seq_both_missing}, asym_missing={seq_asym_missing}) "
                f"< required {min_seq_coverage:.4f}"
            )

    if asym_missing > 0:
        errors.append(f"Teacher-forcing asymmetric missing logprobs at {asym_missing} positions")

    n_cmp = len(diffs)
    global_cov = n_cmp / max(total_expected, 1) if total_expected > 0 else 0.0
    if n_cmp < min_compared_tokens:
        errors.append(
            f"Insufficient comparable teacher-forcing logprobs: n_compared={n_cmp} < {min_compared_tokens}"
        )
        return (
            False,
            {
                "n_compared": n_cmp,
                "total_expected": total_expected,
                "global_coverage": global_cov,
                "both_missing": both_missing,
                "asym_missing": asym_missing,
                "per_seq": per_seq,
            },
            errors,
        )

    diffs_sorted = sorted(diffs)
    mean_d = sum(diffs_sorted) / n_cmp
    p95_idx = min(n_cmp - 1, int(math.ceil(0.95 * n_cmp)) - 1)
    p95_d = diffs_sorted[p95_idx]
    max_d = diffs_sorted[-1]

    if mean_d > max_mean_diff:
        errors.append(f"Teacher-forcing mean |dlogprob| = {mean_d:.4e} > {max_mean_diff:.4e}")
    if p95_d > max_p95_diff:
        errors.append(f"Teacher-forcing p95 |dlogprob| = {p95_d:.4e} > {max_p95_diff:.4e}")
    if max_d > max_abs_diff:
        errors.append(f"Teacher-forcing max |dlogprob| = {max_d:.4e} > {max_abs_diff:.4e}")

    summary = {
        "n_compared": n_cmp,
        "total_expected": total_expected,
        "global_coverage": global_cov,
        "both_missing": both_missing,
        "asym_missing": asym_missing,
        "mean_abs_diff": mean_d,
        "p95_abs_diff": p95_d,
        "max_abs_diff": max_d,
        "per_seq": per_seq,
    }
    return len(errors) == 0, summary, errors


def _record_matches_backend_flags(
    rec: Dict[str, Any],
    expected_reduction_mode: Optional[str],
    expected_deterministic: Optional[bool],
) -> Tuple[bool, str]:
    """Validate (reduction_mode, deterministic) JOINTLY on a single hit-log record."""
    if expected_reduction_mode is None and expected_deterministic is None:
        return True, ""
    if "reduction_mode" not in rec or "deterministic" not in rec:
        return False, f"missing reduction_mode/deterministic fields in record: {rec}"
    rm = str(rec["reduction_mode"])
    raw_det = rec["deterministic"]
    if not isinstance(raw_det, bool):
        return False, f"non-boolean deterministic={raw_det!r} in record: {rec}"
    det = raw_det

    if expected_deterministic is not None and det is not expected_deterministic:
        return (
            False,
            f"deterministic={det} != expected {expected_deterministic} (reduction_mode={rm!r})",
        )
    if expected_reduction_mode is not None:
        if expected_reduction_mode == "fp32_det":
            if not (det is True and rm in ("auto", "fp32_det")):
                return (
                    False,
                    f"expected ('fp32_det'/'auto' with deterministic=True), got ({rm!r}, deterministic={det})",
                )
        elif rm != expected_reduction_mode:
            return False, f"reduction_mode={rm!r} != expected {expected_reduction_mode!r}"
    return True, ""


def check_backend_hits(
    hit_log_path: str,
    *,
    expected_reduction_mode: Optional[str] = None,
    expected_deterministic: Optional[bool] = None,
    expected_run_id: Optional[str] = None,
    expected_stage: Optional[str] = None,
    expect_zero_hits: bool = False,
    nsys_kernel_csv: Optional[str] = None,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    errors: List[str] = []
    if expect_zero_hits:
        if not hit_log_path or not os.path.exists(hit_log_path) or os.path.getsize(hit_log_path) == 0:
            return True, {"total_calls": 0, "expect_zero_hits": True}, []
        # File exists and is non-empty -> inspect to make sure zero calls occurred.
        records = []
        with open(hit_log_path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception as ex:
                    return False, {"total_calls": -1}, [f"Invalid JSON in {hit_log_path}:{line_no}: {ex}"]
                records.append(rec)
        total = sum(int(r.get("calls", 0)) for r in records)
        if total > 0 or records:
            return (
                False,
                {"total_calls": total, "records": len(records), "expect_zero_hits": True},
                [f"Expected 0 HyperGEMM hits for baseline run, but found {len(records)} records ({total} calls) in {hit_log_path}"],
            )
        return True, {"total_calls": 0, "expect_zero_hits": True}, []

    if not hit_log_path or not str(hit_log_path).strip():
        return False, {"total_calls": 0}, ["HyperGEMM backend hit log path is empty"]
    if not os.path.exists(hit_log_path):
        return False, {"total_calls": 0}, [f"HyperGEMM backend hit log missing: {hit_log_path!r}"]

    per_pid_cfg: Dict[Tuple[int, str, bool], int] = {}
    records: List[Dict[str, Any]] = []
    with open(hit_log_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception as ex:
                errors.append(f"Invalid JSON in {hit_log_path}:{line_no}: {ex}")
                continue
            if not isinstance(rec, dict):
                errors.append(f"Non-object JSON in {hit_log_path}:{line_no}")
                continue
            records.append(rec)
            calls = int(rec.get("calls", 0))
            if calls <= 0:
                errors.append(f"Hit log {hit_log_path}:{line_no} has non-positive calls={calls}")
            pid = int(rec.get("pid", -1))
            rm = str(rec.get("reduction_mode", ""))
            det = bool(rec.get("deterministic", False))
            key = (pid, rm, det)
            per_pid_cfg[key] = max(per_pid_cfg.get(key, 0), calls)

            ok_rec, msg_rec = _record_matches_backend_flags(
                rec, expected_reduction_mode, expected_deterministic
            )
            if not ok_rec:
                errors.append(f"Hit log {hit_log_path}:{line_no} (pid={pid}): {msg_rec}")

            if expected_run_id is not None:
                got_rid = rec.get("run_id")
                if got_rid != expected_run_id:
                    errors.append(
                        f"Hit log {hit_log_path}:{line_no} (pid={pid}): run_id={got_rid!r} != expected {expected_run_id!r}"
                    )
            if expected_stage is not None:
                got_st = rec.get("stage")
                if got_st != expected_stage:
                    errors.append(
                        f"Hit log {hit_log_path}:{line_no} (pid={pid}): stage={got_st!r} != expected {expected_stage!r}"
                    )

    total_calls = sum(per_pid_cfg.values())
    if not records or total_calls <= 0:
        errors.append(
            f"HyperGEMM backend hit count is 0 in {hit_log_path} (silent fallback suspected!)"
        )

    pairs_seen = sorted({(str(r.get("reduction_mode", "")), r.get("deterministic")) for r in records})

    nsys_matched: Dict[str, bool] = {}
    if nsys_kernel_csv is not None:
        if not str(nsys_kernel_csv).strip() or not os.path.exists(nsys_kernel_csv):
            errors.append(f"nsys kernel CSV missing or empty path: {nsys_kernel_csv!r}")
        else:
            txt = open(nsys_kernel_csv, encoding="utf-8", errors="ignore").read()
            has_fc1 = bool(re.search(r"fc1_.*swiglu_quant_kernel", txt))
            has_fc2 = bool(re.search(r"fc2_grouped_finalize_kernel", txt))
            nsys_matched = {"fc1_kernel_found": has_fc1, "fc2_kernel_found": has_fc2}
            if not (has_fc1 and has_fc2):
                errors.append(
                    f"nsys kernel proof incomplete in {nsys_kernel_csv}: {nsys_matched}"
                )

    summary = {
        "total_calls": total_calls,
        "records": len(records),
        "worker_pids": len({k[0] for k in per_pid_cfg}),
        "mode_det_pairs_seen": [{"reduction_mode": m, "deterministic": d} for m, d in pairs_seen],
        "nsys_proof": nsys_matched,
    }
    return len(errors) == 0, summary, errors


def _extract_wikitext_ppl(lm_eval_data: Dict[str, Any]) -> Optional[float]:
    results = lm_eval_data.get("results", lm_eval_data)
    wt = results.get("wikitext") if isinstance(results, dict) else None
    if isinstance(wt, dict):
        for key in ("word_perplexity,none", "word_perplexity", "perplexity,none", "perplexity"):
            if key in wt and wt[key] is not None:
                return float(wt[key])
    return None


def compare_perplexity(
    ref_json_path: Optional[str],
    cand_json_path: Optional[str],
    *,
    max_rel_delta: float = 0.01,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    errors: List[str] = []
    ref_data, e_r = _load_json_strict(ref_json_path, "ref_ppl")
    cand_data, e_c = _load_json_strict(cand_json_path, "cand_ppl")
    errors.extend(e_r)
    errors.extend(e_c)
    if errors:
        return False, {"ref_path": ref_json_path, "cand_path": cand_json_path}, errors

    ref_ppl = _extract_wikitext_ppl(ref_data)
    cand_ppl = _extract_wikitext_ppl(cand_data)
    if ref_ppl is None or cand_ppl is None:
        return (
            False,
            {"ref_ppl": ref_ppl, "cand_ppl": cand_ppl},
            [f"Could not extract wikitext perplexity (ref={ref_ppl}, cand={cand_ppl})"],
        )
    if not (math.isfinite(ref_ppl) and math.isfinite(cand_ppl) and ref_ppl > 0 and cand_ppl > 0):
        return (
            False,
            {"ref_ppl": ref_ppl, "cand_ppl": cand_ppl},
            [f"Invalid non-positive/non-finite perplexity (ref={ref_ppl}, cand={cand_ppl})"],
        )

    rel_delta = abs(cand_ppl - ref_ppl) / ref_ppl
    if rel_delta > max_rel_delta:
        errors.append(
            f"WikiText-2 PPL relative delta {rel_delta:.4%} "
            f"(ref={ref_ppl:.4f}, cand={cand_ppl:.4f}) > threshold {max_rel_delta:.2%}"
        )
    return (
        len(errors) == 0,
        {"ref_ppl": ref_ppl, "cand_ppl": cand_ppl, "rel_delta": rel_delta},
        errors,
    )


def verify_serve_json(
    serve_json_path: str,
    *,
    expected_num_prompts: int = 1,
    max_failed_requests: int = 0,
    min_output_tokens_per_req: float = 1.0,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    """Verify a `vllm bench serve --save-result` JSON artifact."""
    data, errors = _load_json_strict(serve_json_path, "serve_json")
    if errors or not isinstance(data, dict):
        if not errors:
            errors.append(f"serve_json root is not an object: {serve_json_path}")
        return False, {"path": serve_json_path}, errors

    completed = data.get("completed")
    failed = data.get("failed")
    num_prompts = data.get("num_prompts")
    if completed is None:
        errors.append(f"serve_json missing 'completed' field: {serve_json_path}")
        completed_i = 0
    else:
        completed_i = int(completed)
        if completed_i < expected_num_prompts:
            errors.append(
                f"serve_json completed={completed_i} < expected_num_prompts={expected_num_prompts}"
            )
    if failed is not None:
        failed_i = int(failed)
        if failed_i > max_failed_requests:
            errors.append(f"serve_json failed={failed_i} > max_failed_requests={max_failed_requests}")
    else:
        failed_i = max(0, int(num_prompts) - completed_i) if num_prompts is not None else 0
        if failed_i > max_failed_requests:
            errors.append(
                f"serve_json inferred failed={failed_i} (num_prompts={num_prompts}, completed={completed_i})"
            )

    in_toks = data.get("total_input_tokens")
    out_toks = data.get("total_output_tokens")
    if in_toks is None or int(in_toks) <= 0:
        errors.append(f"serve_json invalid total_input_tokens={in_toks!r}")
    if out_toks is None or int(out_toks) <= 0:
        errors.append(f"serve_json invalid total_output_tokens={out_toks!r}")
    elif completed_i > 0 and (int(out_toks) / completed_i) < min_output_tokens_per_req:
        errors.append(
            f"serve_json mean output tokens/req {int(out_toks)/completed_i:.2f} < {min_output_tokens_per_req}"
        )

    ttft = data.get("median_ttft_ms", data.get("mean_ttft_ms"))
    tpot = data.get("median_tpot_ms", data.get("mean_tpot_ms", data.get("median_itl_ms", data.get("mean_itl_ms"))))
    out_tp = data.get("output_throughput", data.get("total_token_throughput"))
    for k, v in (("ttft_ms", ttft), ("tpot_or_itl_ms", tpot), ("output_throughput", out_tp)):
        if v is None or not math.isfinite(float(v)) or float(v) <= 0.0:
            errors.append(f"serve_json invalid {k}={v!r}")

    summary = {
        "path": serve_json_path,
        "completed": completed_i,
        "failed": failed_i,
        "total_input_tokens": int(in_toks) if in_toks is not None else 0,
        "total_output_tokens": int(out_toks) if out_toks is not None else 0,
        "median_ttft_ms": data.get("median_ttft_ms"),
        "p99_ttft_ms": data.get("p99_ttft_ms"),
        "median_tpot_ms": data.get("median_tpot_ms"),
        "p99_tpot_ms": data.get("p99_tpot_ms"),
        "output_throughput": out_tp,
        "tail_latency_stable": completed_i >= 30,
    }
    return len(errors) == 0, summary, errors


def verify_throughput_json(
    tp_json_path: str,
    *,
    expected_num_prompts: int = 1,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    """Verify a `vllm bench throughput --output-json` artifact."""
    data, errors = _load_json_strict(tp_json_path, "throughput_json")
    if errors or not isinstance(data, dict):
        if not errors:
            errors.append(f"throughput_json root is not an object: {tp_json_path}")
        return False, {"path": tp_json_path}, errors

    n_req = data.get("num_requests")
    tot_tok = data.get("total_num_tokens")
    elapsed = data.get("elapsed_time")
    tps = data.get("tokens_per_second")
    rps = data.get("requests_per_second")
    if n_req is None or int(n_req) < expected_num_prompts:
        errors.append(f"throughput_json num_requests={n_req!r} < expected {expected_num_prompts}")
    if tot_tok is None or int(tot_tok) <= 0:
        errors.append(f"throughput_json invalid total_num_tokens={tot_tok!r}")
    for k, v in (("elapsed_time", elapsed), ("tokens_per_second", tps), ("requests_per_second", rps)):
        if v is None or not math.isfinite(float(v)) or float(v) <= 0.0:
            errors.append(f"throughput_json invalid {k}={v!r}")

    summary = {
        "path": tp_json_path,
        "num_requests": n_req,
        "total_num_tokens": tot_tok,
        "elapsed_time": elapsed,
        "tokens_per_second": tps,
        "requests_per_second": rps,
    }
    return len(errors) == 0, summary, errors


def _collect_runtime_backend_meta(requested_backend: str, model: str, revision: Optional[str]) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "requested_backend": requested_backend,
        "model": model,
        "model_revision": revision or "default",
        "python_executable": sys.executable,
        "run_id": os.environ.get("HYPERGEMM_VLLM_RUN_ID", ""),
        "stage": os.environ.get("HYPERGEMM_VLLM_STAGE", ""),
        "vllm_use_deep_gemm_e8m0_env": os.environ.get("VLLM_USE_DEEP_GEMM_E8M0", "<unset>"),
    }
    try:
        import torch
        meta["torch_version"] = torch.__version__
        meta["torch_cuda"] = torch.version.cuda
    except Exception as ex:
        meta["torch_error"] = str(ex)
    try:
        import vllm
        from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
        meta["vllm_version"] = vllm.__version__
        meta["vllm_file"] = vllm.__file__
        meta["hypergemm_patch_present"] = hasattr(Fp8MoeBackend, "HYPERGEMM")
    except Exception as ex:
        meta["vllm_error"] = str(ex)
    try:
        import flashinfer
        meta["flashinfer_version"] = getattr(flashinfer, "__version__", "unknown")
    except Exception:
        meta["flashinfer_version"] = "not_installed"
    try:
        import hypergemm
        meta["hypergemm_version"] = hypergemm.__version__
        meta["hypergemm_file"] = hypergemm.__file__
        meta["hypergemm_c_file"] = getattr(getattr(hypergemm, "_C", None), "__file__", "unknown")
    except Exception:
        meta["hypergemm_version"] = "not_installed"
    try:
        from vllm.utils import deep_gemm as dg_util
        meta["has_deep_gemm"] = bool(dg_util.has_deep_gemm())
        meta["is_deep_gemm_supported"] = bool(dg_util.is_deep_gemm_supported())
        meta["is_deep_gemm_e8m0_used"] = bool(dg_util.is_deep_gemm_e8m0_used())
    except Exception:
        pass
    return meta


def _make_llm(args: argparse.Namespace):
    from vllm import LLM

    kwargs: Dict[str, Any] = {
        "model": args.model,
        "tensor_parallel_size": args.tp,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_mem_util,
        "enforce_eager": args.enforce_eager,
        "enable_prefix_caching": False,
        "seed": args.seed,
    }
    if getattr(args, "revision", None):
        kwargs["revision"] = args.revision
    # Group A (native auto): omit moe_backend so unpatched native vLLM uses its exact default.
    if args.backend and args.backend != "auto":
        kwargs["moe_backend"] = args.backend
    return LLM(**kwargs)


def _cmd_run_greedy(args: argparse.Namespace) -> int:
    from vllm import SamplingParams

    prompts = _load_prompts(args.prompts_file)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=args.seed)
    llm = _make_llm(args)
    outs = llm.generate(prompts, sp)
    if len(outs) != len(prompts):
        print(
            f"ERROR: run-greedy returned {len(outs)} outputs for {len(prompts)} prompts",
            file=sys.stderr,
        )
        return 1
    rows = []
    for p_text, o in zip(prompts, outs):
        comp = o.outputs[0]
        rows.append(
            {
                "prompt": p_text,
                "prompt_token_ids": list(o.prompt_token_ids),
                "text": comp.text,
                "token_ids": list(comp.token_ids),
            }
        )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    if args.meta_out:
        meta = _collect_runtime_backend_meta(args.backend, args.model, args.revision)
        meta["num_prompts"] = len(rows)
        meta["max_tokens"] = args.max_tokens
        with open(args.meta_out, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2)
    print(f"[run-greedy] backend={args.backend} wrote {len(rows)} rows -> {args.out}")
    return 0


def _cmd_run_teacher_forcing(args: argparse.Namespace) -> int:
    from vllm import SamplingParams

    try:
        from vllm.inputs import TokensPrompt
    except ImportError:
        TokensPrompt = None  # type: ignore[assignment]

    ref_rows, errs = _load_json_strict(args.ref_greedy, "ref_greedy")
    if errs or not ref_rows:
        print(f"ERROR: invalid ref_greedy: {errs}", file=sys.stderr)
        return 1

    seq_ids = [list(r["prompt_token_ids"]) + list(r["token_ids"]) for r in ref_rows]
    prompts_arg = (
        [TokensPrompt(prompt_token_ids=s) for s in seq_ids]
        if TokensPrompt is not None
        else [{"prompt_token_ids": s} for s in seq_ids]
    )

    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1, seed=args.seed)
    llm = _make_llm(args)
    outs = llm.generate(prompts_arg, sp)
    if len(outs) != len(seq_ids):
        print(
            f"ERROR: run-teacher-forcing returned {len(outs)} outputs for {len(seq_ids)} sequences",
            file=sys.stderr,
        )
        return 1
    rows = []
    for s_ids, o in zip(seq_ids, outs):
        plps = o.prompt_logprobs or []
        if len(plps) != len(s_ids):
            print(
                f"ERROR: prompt_logprobs length {len(plps)} != token_ids length {len(s_ids)}",
                file=sys.stderr,
            )
            return 1
        extracted: List[Optional[float]] = []
        for tid, lp_dict in zip(s_ids, plps):
            if lp_dict is None:
                extracted.append(None)
                continue
            entry = lp_dict.get(tid)
            if entry is None:
                extracted.append(None)
            elif hasattr(entry, "logprob"):
                extracted.append(float(entry.logprob))
            else:
                extracted.append(float(entry))
        rows.append({"token_ids": s_ids, "logprobs": extracted})
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    if args.meta_out:
        meta = _collect_runtime_backend_meta(args.backend, args.model, args.revision)
        meta["num_sequences"] = len(rows)
        with open(args.meta_out, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2)
    print(f"[run-teacher-forcing] backend={args.backend} wrote {len(rows)} sequences -> {args.out}")
    return 0


def _cmd_summarize_serve(args: argparse.Namespace) -> int:
    """Aggregate multi-round interleaved `vllm bench serve` JSONs and validate every round."""
    grouped: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = {}
    errors: List[str] = []
    for spec in args.inputs:
        # Format: group:input_len:concurrency:round:path
        parts = spec.split(":", 4)
        if len(parts) != 5:
            errors.append(f"Invalid --inputs spec (expected group:ilen:conc:round:path): {spec!r}")
            continue
        grp, ilen_s, conc_s, rnd_s, path = parts
        ok, summ, errs = verify_serve_json(
            path,
            expected_num_prompts=args.expected_num_prompts,
            max_failed_requests=args.max_failed_requests,
        )
        if not ok:
            errors.extend([f"[{grp} in={ilen_s} c={conc_s} r={rnd_s}] {e}" for e in errs])
        grouped.setdefault((grp, int(ilen_s), int(conc_s)), []).append(
            {"round": int(rnd_s), "passed": ok, **summ}
        )

    rows = []
    for (grp, ilen, conc), items in sorted(grouped.items()):
        def _med(key: str):
            vals = [float(x[key]) for x in items if x.get(key) is not None]
            return statistics.median(vals) if vals else None

        rows.append(
            {
                "group": grp,
                "input_len": ilen,
                "concurrency": conc,
                "rounds": len(items),
                "completed_total": sum(int(x["completed"]) for x in items),
                "failed_total": sum(int(x["failed"]) for x in items),
                "median_ttft_ms": _med("median_ttft_ms"),
                "p99_ttft_ms_med": _med("p99_ttft_ms"),
                "median_tpot_ms": _med("median_tpot_ms"),
                "p99_tpot_ms_med": _med("p99_tpot_ms"),
                "output_throughput_med": _med("output_throughput"),
                "tail_latency_stable": all(bool(x["tail_latency_stable"]) for x in items),
                "per_round": items,
            }
        )

    report = {"passed": len(errors) == 0, "errors": errors, "summary": rows}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    if errors:
        for e in errors:
            print(f"FAIL [summarize-serve]: {e}", file=sys.stderr)
        return 1
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    all_errors: List[str] = []
    report: Dict[str, Any] = {"label": args.label}
    checks_run = 0

    expected_prompts: Optional[List[str]] = None
    if args.prompts_file is not None:
        try:
            expected_prompts = _load_prompts(args.prompts_file)
        except Exception as ex:
            all_errors.append(str(ex))

    ref_greedy_data: Optional[List[Dict[str, Any]]] = None
    if args.ref_greedy is not None or args.cand_greedy is not None:
        checks_run += 1
        rg, e_rg = _load_json_strict(args.ref_greedy, "ref_greedy")
        cg, e_cg = _load_json_strict(args.cand_greedy, "cand_greedy")
        if e_rg or e_cg:
            all_errors.extend(e_rg + e_cg)
            report["greedy"] = {"passed": False, "errors": e_rg + e_cg}
        else:
            ref_greedy_data = rg
            ok_g, sum_g, err_g = compare_greedy(
                rg,
                cg,
                expected_prompts=expected_prompts,
                min_exact_match_rate=args.min_exact_match_rate,
                min_mean_prefix_ratio=args.min_mean_prefix_ratio,
                min_prompt_prefix_ratio=args.min_prompt_prefix_ratio,
                max_length_mismatch_rate=args.max_length_mismatch_rate,
            )
            report["greedy"] = {"passed": ok_g, **sum_g}
            all_errors.extend(err_g)

    if args.ref_tf is not None or args.cand_tf is not None:
        checks_run += 1
        rt, e_rt = _load_json_strict(args.ref_tf, "ref_tf")
        ct, e_ct = _load_json_strict(args.cand_tf, "cand_tf")
        if e_rt or e_ct:
            all_errors.extend(e_rt + e_ct)
            report["teacher_forcing"] = {"passed": False, "errors": e_rt + e_ct}
        else:
            ok_t, sum_t, err_t = compare_teacher_forcing(
                rt,
                ct,
                ref_greedy_rows=ref_greedy_data,
                max_mean_diff=args.max_tf_mean_diff,
                max_p95_diff=args.max_tf_p95_diff,
                max_abs_diff=args.max_tf_max_diff,
                min_seq_coverage=args.min_tf_coverage,
            )
            report["teacher_forcing"] = {"passed": ok_t, **sum_t}
            all_errors.extend(err_t)

    if args.hit_log is not None or args.expect_zero_hits:
        checks_run += 1
        exp_det = None
        if args.expected_deterministic is not None:
            exp_det = args.expected_deterministic.lower() in ("1", "true", "yes")
        ok_h, sum_h, err_h = check_backend_hits(
            args.hit_log or "",
            expected_reduction_mode=args.expected_reduction_mode,
            expected_deterministic=exp_det,
            expected_run_id=args.expected_run_id,
            expected_stage=args.expected_stage,
            expect_zero_hits=args.expect_zero_hits,
            nsys_kernel_csv=args.nsys_kernel_csv,
        )
        report["backend_hits"] = {"passed": ok_h, **sum_h}
        all_errors.extend(err_h)

    if args.ref_ppl is not None or args.cand_ppl is not None or args.require_ppl:
        checks_run += 1
        ok_p, sum_p, err_p = compare_perplexity(
            args.ref_ppl, args.cand_ppl, max_rel_delta=args.max_ppl_rel_delta
        )
        report["perplexity"] = {"passed": ok_p, "status": "VERIFIED" if ok_p else "FAILED", **sum_p}
        all_errors.extend(err_p)
    else:
        report["perplexity"] = {"status": "SKIPPED_UNVERIFIED"}

    if args.serve_json:
        checks_run += 1
        serve_results = []
        for sp in args.serve_json:
            ok_s, sum_s, err_s = verify_serve_json(
                sp,
                expected_num_prompts=args.expected_num_prompts,
                max_failed_requests=args.max_failed_requests,
            )
            serve_results.append({"passed": ok_s, **sum_s})
            all_errors.extend(err_s)
        report["serve_benchmarks"] = serve_results

    if args.throughput_json:
        checks_run += 1
        tp_results = []
        for tp in args.throughput_json:
            ok_tp, sum_tp, err_tp = verify_throughput_json(
                tp, expected_num_prompts=args.expected_num_prompts
            )
            tp_results.append({"passed": ok_tp, **sum_tp})
            all_errors.extend(err_tp)
        report["throughput_benchmarks"] = tp_results

    if checks_run == 0:
        all_errors.append("No verification checks were specified (refusing no-op PASS).")

    report["checks_run"] = checks_run
    report["passed"] = len(all_errors) == 0
    report["errors"] = all_errors

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    if all_errors:
        for e in all_errors:
            print(f"FAIL [{args.label}]: {e}", file=sys.stderr)
        return 1
    print(f"PASS [{args.label}]: all verification gates satisfied.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_g = sub.add_parser("run-greedy")
    p_g.add_argument("--model", required=True)
    p_g.add_argument("--revision", default=None)
    p_g.add_argument("--tp", type=int, default=1)
    p_g.add_argument("--backend", required=True, help="'auto' (omit flag), 'triton', or 'hypergemm'")
    p_g.add_argument("--prompts-file", default=None)
    p_g.add_argument("--max-tokens", type=int, default=128)
    p_g.add_argument("--max-model-len", type=int, default=9216)
    p_g.add_argument("--gpu-mem-util", type=float, default=0.85)
    p_g.add_argument("--seed", type=int, default=0)
    p_g.add_argument("--enforce-eager", action="store_true")
    p_g.add_argument("--out", required=True)
    p_g.add_argument("--meta-out", default=None)

    p_t = sub.add_parser("run-teacher-forcing")
    p_t.add_argument("--model", required=True)
    p_t.add_argument("--revision", default=None)
    p_t.add_argument("--tp", type=int, default=1)
    p_t.add_argument("--backend", required=True, help="'auto' (omit flag), 'triton', or 'hypergemm'")
    p_t.add_argument("--ref-greedy", required=True)
    p_t.add_argument("--max-model-len", type=int, default=9216)
    p_t.add_argument("--gpu-mem-util", type=float, default=0.85)
    p_t.add_argument("--seed", type=int, default=0)
    p_t.add_argument("--enforce-eager", action="store_true")
    p_t.add_argument("--out", required=True)
    p_t.add_argument("--meta-out", default=None)

    p_s = sub.add_parser("summarize-serve")
    p_s.add_argument("--inputs", nargs="+", required=True, help="group:input_len:concurrency:round:path")
    p_s.add_argument("--expected-num-prompts", type=int, default=1)
    p_s.add_argument("--max-failed-requests", type=int, default=0)
    p_s.add_argument("--out", default=None)

    p_v = sub.add_parser("verify")
    p_v.add_argument("--label", default="hypergemm")
    p_v.add_argument("--prompts-file", default=None)
    p_v.add_argument("--ref-greedy", default=None)
    p_v.add_argument("--cand-greedy", default=None)
    p_v.add_argument("--ref-tf", default=None)
    p_v.add_argument("--cand-tf", default=None)
    p_v.add_argument("--hit-log", default=None)
    p_v.add_argument("--expected-reduction-mode", default=None)
    p_v.add_argument("--expected-deterministic", default=None)
    p_v.add_argument("--expected-run-id", default=None)
    p_v.add_argument("--expected-stage", default=None)
    p_v.add_argument("--expect-zero-hits", action="store_true")
    p_v.add_argument("--nsys-kernel-csv", default=None)
    p_v.add_argument("--ref-ppl", default=None)
    p_v.add_argument("--cand-ppl", default=None)
    p_v.add_argument("--require-ppl", action="store_true")
    p_v.add_argument("--serve-json", action="append", default=[])
    p_v.add_argument("--throughput-json", action="append", default=[])
    p_v.add_argument("--expected-num-prompts", type=int, default=1)
    p_v.add_argument("--max-failed-requests", type=int, default=0)
    p_v.add_argument("--min-exact-match-rate", type=float, default=0.50)
    p_v.add_argument("--min-mean-prefix-ratio", type=float, default=0.50)
    p_v.add_argument("--min-prompt-prefix-ratio", type=float, default=0.15)
    p_v.add_argument("--max-length-mismatch-rate", type=float, default=0.0)
    p_v.add_argument("--max-tf-mean-diff", type=float, default=0.05)
    p_v.add_argument("--max-tf-p95-diff", type=float, default=0.15)
    p_v.add_argument("--max-tf-max-diff", type=float, default=0.50)
    p_v.add_argument("--min-tf-coverage", type=float, default=1.0)
    p_v.add_argument("--max-ppl-rel-delta", type=float, default=0.01)
    p_v.add_argument("--out", default=None)

    args = ap.parse_args()
    if args.cmd == "run-greedy":
        return _cmd_run_greedy(args)
    if args.cmd == "run-teacher-forcing":
        return _cmd_run_teacher_forcing(args)
    if args.cmd == "summarize-serve":
        return _cmd_summarize_serve(args)
    return _cmd_verify(args)


if __name__ == "__main__":
    sys.exit(main())
