"""Verify exported Nsight Compute (ncu) CSV files actually captured target HyperGEMM kernels.

Fails non-zero if the CSV is missing, empty, or missing any required target kernel pattern
(prevents accidentally capturing unrelated warmup kernels via fragile launch-skip indices).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from typing import List


def verify_ncu_csv(csv_path: str, required_patterns: List[str]) -> tuple[bool, dict, List[str]]:
    errors: List[str] = []
    if not csv_path or not os.path.exists(csv_path):
        return False, {"csv_path": csv_path}, [f"NCU CSV does not exist: {csv_path!r}"]
    if os.path.getsize(csv_path) <= 0:
        return False, {"csv_path": csv_path}, [f"NCU CSV is empty (0 bytes): {csv_path}"]

    kernel_names: List[str] = []
    with open(csv_path, encoding="utf-8", errors="ignore") as f:
        raw_lines = f.readlines()
    # Skip any tool preamble lines (e.g. `==PROF==`, `Generating SQLite...`, `Processing ...`)
    header_idx = None
    for idx, ln in enumerate(raw_lines):
        if ln.startswith("=="):
            continue
        if any(tok in ln for tok in ('"Kernel Name"', "Kernel Name,", ",Name", "kernel_name")):
            header_idx = idx
            break
    if header_idx is None:
        return (
            False,
            {"csv_path": csv_path},
            [f"NCU/NSYS CSV missing header line with Kernel Name / Name: {csv_path}"],
        )
    lines = [ln for ln in raw_lines[header_idx:] if ln.strip() and not ln.startswith("==")]

    reader = csv.DictReader(lines)
    name_col = None
    if reader.fieldnames:
        for cand in ("Kernel Name", "Name", "kernel_name"):
            if cand in reader.fieldnames:
                name_col = cand
                break
    if name_col is None:
        return (
            False,
            {"csv_path": csv_path, "fieldnames": reader.fieldnames},
            [f"NCU CSV missing 'Kernel Name' column (found {reader.fieldnames})"],
        )

    for row in reader:
        kn = (row.get(name_col) or "").strip()
        if kn:
            kernel_names.append(kn)

    unique_kernels = sorted(set(kernel_names))
    if not unique_kernels:
        errors.append(f"NCU CSV contains 0 captured kernels: {csv_path}")

    matched = {}
    for pat in required_patterns:
        rx = re.compile(pat)
        hits = [k for k in unique_kernels if rx.search(k)]
        matched[pat] = hits
        if not hits:
            errors.append(
                f"Required target kernel pattern {pat!r} NOT found in {csv_path}; "
                f"captured kernels: {unique_kernels[:10]}"
            )

    summary = {
        "csv_path": csv_path,
        "total_rows": len(kernel_names),
        "unique_kernels": unique_kernels,
        "matched": matched,
        "passed": len(errors) == 0,
        "errors": errors,
    }
    return len(errors) == 0, summary, errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--require-pattern", action="append", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ok, summary, errors = verify_ncu_csv(args.csv, args.require_pattern)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if not ok:
        for e in errors:
            print(f"FAIL [verify_ncu_export]: {e}", file=sys.stderr)
        return 1
    print("PASS [verify_ncu_export]: all required target HyperGEMM kernels captured.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
