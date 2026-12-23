"""Comprehensive M6.1 fault-injection, Appendix regression, NCU export, and full shell rehearsal tests.

Covers:
  - Exact 3 external-review Appendix counterexamples (empty PPL path, 1/99 sparse TF coverage,
    contradictory backend flags across hit-log records) + valid baseline.
  - Half-missing paired CLI arguments, zero-check no-op calls, `--require-ppl` enforcement.
  - Stale `run_id` / cross-stage `stage` hit-log reuse, `--expect-zero-hits` baseline guard.
  - Greedy total mismatch, length truncation, prompt mismatch, and TF sequence mismatch.
  - `vllm bench serve` JSON validation (partial request failures, missing fields, 0 tokens).
  - `vllm bench throughput` JSON validation.
  - `benchmarks/verify_ncu_export.py` pass & wrong-kernel failure cases.
  - Full local mock-CLI end-to-end rehearsal of `benchmarks/e2e_vllm_qwen3.sh` (PASS + resume + FAIL).
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VERIFIER = ROOT / "benchmarks" / "e2e_vllm_verify.py"
NCU_VERIFIER = ROOT / "benchmarks" / "verify_ncu_export.py"
E2E_SH = ROOT / "benchmarks" / "e2e_vllm_qwen3.sh"
DEPLOY_SH = ROOT / "scripts" / "cloud_deploy.sh"
NCU_SH = ROOT / "benchmarks" / "profile_ncu.sh"


def _write_json(path: Path, obj) -> str:
    path.write_text(json.dumps(obj), encoding="utf-8")
    return str(path)


def _run_verify(*extra_args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(VERIFIER), "verify", *extra_args],
        capture_output=True,
        text=True,
        check=False,
    )


def _valid_fixture(tmp_path: Path):
    ref_g = _write_json(
        tmp_path / "ref_g.json",
        [
            {"prompt": "p0", "prompt_token_ids": [1, 2], "token_ids": [10, 11, 12, 13]},
            {"prompt": "p1", "prompt_token_ids": [3, 4], "token_ids": [20, 21, 22, 23]},
        ],
    )
    cand_g = _write_json(
        tmp_path / "cand_g.json",
        [
            {"prompt": "p0", "prompt_token_ids": [1, 2], "token_ids": [10, 11, 12, 13]},
            {"prompt": "p1", "prompt_token_ids": [3, 4], "token_ids": [20, 21, 22, 23]},
        ],
    )
    ref_tf = _write_json(
        tmp_path / "ref_tf.json",
        [
            {"token_ids": [1, 2, 10, 11, 12, 13], "logprobs": [None, -1.0, -0.5, -0.2, -0.3, -0.1]},
            {"token_ids": [3, 4, 20, 21, 22, 23], "logprobs": [None, -2.0, -0.3, -0.4, -0.2, -0.5]},
        ],
    )
    cand_tf = _write_json(
        tmp_path / "cand_tf.json",
        [
            {"token_ids": [1, 2, 10, 11, 12, 13], "logprobs": [None, -1.01, -0.49, -0.21, -0.29, -0.11]},
            {"token_ids": [3, 4, 20, 21, 22, 23], "logprobs": [None, -2.01, -0.31, -0.39, -0.21, -0.49]},
        ],
    )
    hit_log = tmp_path / "hits.jsonl"
    hit_log.write_text(
        json.dumps(
            {
                "event": "first_hit",
                "pid": 1001,
                "calls": 1,
                "reduction_mode": "fp32_det",
                "deterministic": True,
                "run_id": "run_001",
                "stage": "stage1_C_tf",
            }
        )
        + "\n"
        + json.dumps(
            {
                "event": "atexit_summary",
                "pid": 1001,
                "calls": 48,
                "reduction_mode": "fp32_det",
                "deterministic": True,
                "run_id": "run_001",
                "stage": "stage1_C_tf",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ref_ppl = _write_json(tmp_path / "ref_ppl.json", {"results": {"wikitext": {"word_perplexity,none": 10.0}}})
    cand_ppl = _write_json(tmp_path / "cand_ppl.json", {"results": {"wikitext": {"word_perplexity,none": 10.04}}})
    nsys_csv = tmp_path / "nsys.csv"
    nsys_csv.write_text(
        "Name\nhypergemm::fc1_b_swiglu_quant_kernel\nhypergemm::fc2_grouped_finalize_kernel\n",
        encoding="utf-8",
    )
    serve_ok = _write_json(
        tmp_path / "serve_ok.json",
        {
            "num_prompts": 16,
            "completed": 16,
            "failed": 0,
            "total_input_tokens": 16384,
            "total_output_tokens": 2048,
            "median_ttft_ms": 42.5,
            "p99_ttft_ms": 55.1,
            "median_tpot_ms": 12.3,
            "p99_tpot_ms": 14.8,
            "output_throughput": 125.4,
        },
    )
    tp_ok = _write_json(
        tmp_path / "tp_ok.json",
        {
            "num_requests": 16,
            "total_num_tokens": 18432,
            "elapsed_time": 12.5,
            "tokens_per_second": 1474.5,
            "requests_per_second": 1.28,
        },
    )
    return {
        "ref_g": ref_g,
        "cand_g": cand_g,
        "ref_tf": ref_tf,
        "cand_tf": cand_tf,
        "hit_log": str(hit_log),
        "ref_ppl": ref_ppl,
        "cand_ppl": cand_ppl,
        "nsys_csv": str(nsys_csv),
        "serve_ok": serve_ok,
        "tp_ok": tp_ok,
    }


def test_e2e_verify_passing_baseline(tmp_path: Path):
    fx = _valid_fixture(tmp_path)
    res = _run_verify(
        "--label", "pass_case",
        "--ref-greedy", fx["ref_g"],
        "--cand-greedy", fx["cand_g"],
        "--ref-tf", fx["ref_tf"],
        "--cand-tf", fx["cand_tf"],
        "--hit-log", fx["hit_log"],
        "--expected-reduction-mode", "fp32_det",
        "--expected-deterministic", "true",
        "--expected-run-id", "run_001",
        "--expected-stage", "stage1_C_tf",
        "--nsys-kernel-csv", fx["nsys_csv"],
        "--ref-ppl", fx["ref_ppl"],
        "--cand-ppl", fx["cand_ppl"],
        "--require-ppl",
        "--serve-json", fx["serve_ok"],
        "--throughput-json", fx["tp_ok"],
        "--expected-num-prompts", "16",
    )
    assert res.returncode == 0, res.stderr


def test_appendix_three_review_regressions(tmp_path: Path):
    """Exact reproduction of all 3 counterexamples from HyperGEMM-M6-review.md Appendix."""
    ppl = _write_json(tmp_path / "ppl.json", {"results": {"wikitext": {"word_perplexity,none": 10.0}}})
    good = _write_json(tmp_path / "good.json", [{"token_ids": [1, 2, 3], "logprobs": [None, -0.2, -0.3]}])
    sparse = _write_json(tmp_path / "sparse.json", [{"token_ids": list(range(100)), "logprobs": [None] * 99 + [-0.1]}])
    hits = tmp_path / "hits.jsonl"

    def rec(pid, mode, det):
        return json.dumps(dict(pid=pid, calls=1, reduction_mode=mode, deterministic=det)) + "\n"

    hits.write_text(rec(1, "fp32_det", True), encoding="utf-8")

    def mk_args(tf, cand_ppl):
        return [
            "--ref-tf", tf, "--cand-tf", tf,
            "--ref-ppl", ppl, "--cand-ppl", cand_ppl,
            "--hit-log", str(hits),
            "--expected-reduction-mode", "fp32_det",
            "--expected-deterministic", "true",
        ]

    # 1. Valid baseline passes
    assert _run_verify(*mk_args(good, ppl)).returncode == 0
    # 2. Empty PPL path MUST fail (was silently skipped!)
    r_empty_ppl = _run_verify(*mk_args(good, ""))
    assert r_empty_ppl.returncode != 0
    # 3. Sparse 1/99 comparable MUST fail (both-None positions were silently skipped!)
    r_sparse = _run_verify(*mk_args(sparse, ppl))
    assert r_sparse.returncode != 0
    assert "coverage" in r_sparse.stderr.lower()
    # 4. Contradictory backend flags across two records MUST fail!
    hits.write_text(rec(1, "fp32_det", False) + rec(2, "bf16_atomic", True), encoding="utf-8")
    r_contradict = _run_verify(*mk_args(good, ppl))
    assert r_contradict.returncode != 0


def test_fault_noop_and_half_missing_args_fail(tmp_path: Path):
    fx = _valid_fixture(tmp_path)
    # Zero checks -> refuse no-op PASS
    assert _run_verify("--label", "noop").returncode != 0
    # Half-missing paired args
    assert _run_verify("--ref-tf", fx["ref_tf"]).returncode != 0
    assert _run_verify("--ref-greedy", fx["ref_g"], "--cand-greedy", "").returncode != 0
    assert _run_verify("--ref-tf", fx["ref_tf"], "--cand-tf", fx["cand_tf"], "--require-ppl").returncode != 0


def test_fault_greedy_total_mismatch_and_truncation(tmp_path: Path):
    fx = _valid_fixture(tmp_path)
    bad_g = _write_json(
        tmp_path / "bad_g.json",
        [
            {"prompt": "p0", "prompt_token_ids": [1, 2], "token_ids": [99, 98, 97, 96]},
            {"prompt": "p1", "prompt_token_ids": [3, 4], "token_ids": [89, 88, 87, 86]},
        ],
    )
    assert _run_verify("--ref-greedy", fx["ref_g"], "--cand-greedy", bad_g).returncode != 0

    short_g = _write_json(
        tmp_path / "short_g.json",
        [
            {"prompt": "p0", "prompt_token_ids": [1, 2], "token_ids": [10, 11]},
            {"prompt": "p1", "prompt_token_ids": [3, 4], "token_ids": [20, 21, 22, 23]},
        ],
    )
    r_short = _run_verify("--ref-greedy", fx["ref_g"], "--cand-greedy", short_g)
    assert r_short.returncode != 0
    assert "length mismatch" in r_short.stderr.lower()


def test_fault_zero_logprobs_and_tf_drift_fail(tmp_path: Path):
    fx = _valid_fixture(tmp_path)
    all_none = _write_json(tmp_path / "none.json", [{"token_ids": [1, 2, 3], "logprobs": [None, None, None]}])
    assert _run_verify("--ref-tf", all_none, "--cand-tf", all_none).returncode != 0

    bad_tf = _write_json(
        tmp_path / "bad_tf.json",
        [
            {"token_ids": [1, 2, 10, 11, 12, 13], "logprobs": [None, -1.0, -0.5, -2.5, -0.3, -0.1]},
            {"token_ids": [3, 4, 20, 21, 22, 23], "logprobs": [None, -2.0, -0.3, -0.4, -0.2, -0.5]},
        ],
    )
    assert _run_verify("--ref-tf", fx["ref_tf"], "--cand-tf", bad_tf).returncode != 0


def test_fault_hit_log_stale_run_id_stage_and_baseline_zero_hits(tmp_path: Path):
    fx = _valid_fixture(tmp_path)
    # Wrong run_id (stale leftover file!)
    r_stale = _run_verify(
        "--hit-log", fx["hit_log"],
        "--expected-reduction-mode", "fp32_det",
        "--expected-deterministic", "true",
        "--expected-run-id", "run_999",
    )
    assert r_stale.returncode != 0
    assert "run_id" in r_stale.stderr

    # Wrong stage (cross-stage reuse!)
    r_stage = _run_verify(
        "--hit-log", fx["hit_log"],
        "--expected-reduction-mode", "fp32_det",
        "--expected-deterministic", "true",
        "--expected-stage", "stage4_r1_C",
    )
    assert r_stage.returncode != 0
    assert "stage" in r_stage.stderr

    # Expect zero hits for baseline A/B: empty/missing passes, non-empty fails!
    assert _run_verify("--hit-log", str(tmp_path / "nonexistent.jsonl"), "--expect-zero-hits").returncode == 0
    assert _run_verify("--hit-log", fx["hit_log"], "--expect-zero-hits").returncode != 0


def test_fault_serve_and_throughput_json_partial_failure(tmp_path: Path):
    # Partial failure in serve JSON (failed=1 / completed < expected)
    bad_serve = _write_json(
        tmp_path / "bad_serve.json",
        {
            "num_prompts": 16,
            "completed": 15,
            "failed": 1,
            "total_input_tokens": 15360,
            "total_output_tokens": 1920,
            "median_ttft_ms": 40.0,
            "median_tpot_ms": 12.0,
            "output_throughput": 120.0,
        },
    )
    r_s = _run_verify("--serve-json", bad_serve, "--expected-num-prompts", "16")
    assert r_s.returncode != 0
    assert "completed" in r_s.stderr or "failed" in r_s.stderr

    bad_tp = _write_json(
        tmp_path / "bad_tp.json",
        {"num_requests": 16, "total_num_tokens": 0, "elapsed_time": 10.0, "tokens_per_second": 0.0, "requests_per_second": 1.6},
    )
    assert _run_verify("--throughput-json", bad_tp, "--expected-num-prompts", "16").returncode != 0


def test_verify_ncu_export_pass_and_wrong_kernel_fail(tmp_path: Path):
    good_csv = tmp_path / "good_ncu.csv"
    good_csv.write_text(
        '==PROF== Connected to process\n'
        '"ID","Kernel Name","Metric Name","Metric Value"\n'
        '0,"hypergemm::fc1_b_swiglu_quant_kernel(...)","sm__pipe_tensor","75.2"\n'
        '1,"hypergemm::fc2_grouped_finalize_kernel(...)","sm__pipe_tensor","71.0"\n',
        encoding="utf-8",
    )
    r_ok = subprocess.run(
        [
            sys.executable, str(NCU_VERIFIER),
            "--csv", str(good_csv),
            "--require-pattern", r"fc1_.*swiglu_quant_kernel",
            "--require-pattern", r"fc2_grouped_finalize_kernel",
        ],
        capture_output=True, text=True, check=False,
    )
    assert r_ok.returncode == 0, r_ok.stderr

    warmup_only_csv = tmp_path / "warmup_only.csv"
    warmup_only_csv.write_text(
        '"ID","Kernel Name","Metric Name","Metric Value"\n'
        '0,"cutlass_bf16_gemm_4096","sm__pipe_tensor","90.0"\n',
        encoding="utf-8",
    )
    r_bad = subprocess.run(
        [
            sys.executable, str(NCU_VERIFIER),
            "--csv", str(warmup_only_csv),
            "--require-pattern", r"fc1_.*swiglu_quant_kernel",
        ],
        capture_output=True, text=True, check=False,
    )
    assert r_bad.returncode != 0
    assert "NOT found" in r_bad.stderr


def test_shell_scripts_syntax_and_no_swallowed_failures():
    for sh in (E2E_SH, DEPLOY_SH, NCU_SH):
        chk = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"bash -n failed on {sh}: {chk.stderr}"
    txt = E2E_SH.read_text(encoding="utf-8")
    for line in txt.splitlines():
        if "bench serve" in line or "lm_eval" in line:
            assert "|| true" not in line, f"Swallowed failure in e2e script: {line}"
    assert "--no-enable-prefix-caching" in txt
    assert "--ignore-eos" in txt
    assert "A_native_auto" in txt
    assert "B_triton" in txt
    assert "C_hypergemm_fp32_det" in txt
    assert "bf16_atomic" in txt


def _make_mock_cloud_bin(mock_dir: Path, *, inject_fail_serve: bool = False, inject_empty_ppl: bool = False):
    """Create tiny mock `vllm`, `lm_eval`, and python wrapper so `e2e_vllm_qwen3.sh` runs end-to-end locally."""
    mock_dir.mkdir(parents=True, exist_ok=True)

    # Mock vllm (handles `serve` with a real tiny HTTP /health server AND `bench serve` writing JSON)
    mock_vllm = mock_dir / "vllm"
    mock_vllm.write_text(
        f"""#!{sys.executable}
import http.server, json, os, socketserver, sys

args = sys.argv[1:]
cmd = args[0] if args else ""

def _arg(flag, default=None):
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            return args[idx + 1]
    return default

if cmd == "serve":
    port = int(_arg("--port", "8123"))
    backend = _arg("--moe-backend", "auto")
    print(f"INFO mock vllm serve starting with moe_backend={{backend}}", flush=True)
    hit_log = os.environ.get("HYPERGEMM_VLLM_HIT_LOG", "").strip()
    if backend == "hypergemm" and hit_log:
        rec = {{
            "event": "first_hit",
            "pid": os.getpid(),
            "calls": 12,
            "reduction_mode": os.environ.get("HYPERGEMM_VLLM_REDUCTION_MODE", "fp32_det"),
            "deterministic": os.environ.get("HYPERGEMM_VLLM_DETERMINISTIC", "1") not in ("0", "false"),
            "run_id": os.environ.get("HYPERGEMM_VLLM_RUN_ID", ""),
            "stage": os.environ.get("HYPERGEMM_VLLM_STAGE", ""),
        }}
        with open(hit_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\\n")

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
        def log_message(self, *a):
            pass

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), H) as httpd:
        httpd.serve_forever()

elif cmd == "bench" and len(args) > 1 and args[1] == "serve":
    res_dir = _arg("--result-dir")
    res_fn = _arg("--result-filename")
    np = int(_arg("--num-prompts", "4"))
    ilen = int(_arg("--random-input-len", "1024"))
    olen = int(_arg("--random-output-len", "128"))
    if res_dir and res_fn:
        failed = 1 if ({inject_fail_serve!r} and ilen >= 1024) else 0
        completed = np - failed
        out = {{
            "num_prompts": np,
            "completed": completed,
            "failed": failed,
            "total_input_tokens": completed * ilen,
            "total_output_tokens": completed * olen,
            "median_ttft_ms": 25.0 + ilen * 0.01,
            "p99_ttft_ms": 35.0 + ilen * 0.01,
            "median_tpot_ms": 9.5,
            "p99_tpot_ms": 11.2,
            "output_throughput": 150.0,
        }}
        os.makedirs(res_dir, exist_ok=True)
        with open(os.path.join(res_dir, res_fn), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    sys.exit(0)
else:
    sys.exit(2)
""",
        encoding="utf-8",
    )
    mock_vllm.chmod(mock_vllm.stat().st_mode | stat.S_IEXEC)

    # Mock lm_eval
    mock_lme = mock_dir / "lm_eval"
    mock_lme.write_text(
        f"""#!{sys.executable}
import json, os, sys
args = sys.argv[1:]
margs = args[args.index("--model_args") + 1]
out_dir = args[args.index("--output_path") + 1]
os.makedirs(out_dir, exist_ok=True)
hit_log = os.environ.get("HYPERGEMM_VLLM_HIT_LOG", "").strip()
if "moe_backend=hypergemm" in margs and hit_log:
    rec = {{
        "event": "first_hit",
        "pid": os.getpid(),
        "calls": 8,
        "reduction_mode": os.environ.get("HYPERGEMM_VLLM_REDUCTION_MODE", "fp32_det"),
        "deterministic": os.environ.get("HYPERGEMM_VLLM_DETERMINISTIC", "1") not in ("0", "false"),
        "run_id": os.environ.get("HYPERGEMM_VLLM_RUN_ID", ""),
        "stage": os.environ.get("HYPERGEMM_VLLM_STAGE", ""),
    }}
    with open(hit_log, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\\n")
if not {inject_empty_ppl!r}:
    ppl = 10.02 if "moe_backend=hypergemm" in margs else 10.00
    with open(os.path.join(out_dir, "results_2026.json"), "w", encoding="utf-8") as f:
        json.dump({{"results": {{"wikitext": {{"word_perplexity,none": ppl}}}}}}, f)
""",
        encoding="utf-8",
    )
    mock_lme.chmod(mock_lme.stat().st_mode | stat.S_IEXEC)

    # Mock python runner that intercepts ONLY `run-greedy` / `run-teacher-forcing` and delegates `verify` / `summarize-serve` to REAL python!
    mock_py = mock_dir / "mock_python"
    mock_py.write_text(
        f"""#!{sys.executable}
import json, os, subprocess, sys

argv = sys.argv[1:]
if len(argv) >= 2 and argv[0].endswith("e2e_vllm_verify.py") and argv[1] in ("run-greedy", "run-teacher-forcing"):
    cmd = argv[1]
    def _arg(flag, default=None):
        return argv[argv.index(flag) + 1] if flag in argv else default
    backend = _arg("--backend", "auto")
    out_p = _arg("--out")
    meta_p = _arg("--meta-out")
    hit_log = os.environ.get("HYPERGEMM_VLLM_HIT_LOG", "").strip()
    if backend == "hypergemm" and hit_log:
        rec = {{
            "event": "first_hit",
            "pid": os.getpid(),
            "calls": 6,
            "reduction_mode": os.environ.get("HYPERGEMM_VLLM_REDUCTION_MODE", "fp32_det"),
            "deterministic": os.environ.get("HYPERGEMM_VLLM_DETERMINISTIC", "1") not in ("0", "false"),
            "run_id": os.environ.get("HYPERGEMM_VLLM_RUN_ID", ""),
            "stage": os.environ.get("HYPERGEMM_VLLM_STAGE", ""),
        }}
        with open(hit_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\\n")
    if cmd == "run-greedy":
        pf = _arg("--prompts-file")
        prompts = json.load(open(pf))["prompts"]
        rows = []
        for i, p in enumerate(prompts):
            rows.append({{"prompt": p, "prompt_token_ids": [100 + i, 200 + i], "text": "ok", "token_ids": [10, 11, 12, 13]}})
        json.dump(rows, open(out_p, "w"))
    else:
        rg = json.load(open(_arg("--ref-greedy")))
        delta = 0.005 if backend == "hypergemm" else 0.0
        rows = []
        for r in rg:
            s = r["prompt_token_ids"] + r["token_ids"]
            lps = [None] + [-0.5 - delta * (k % 2) for k in range(1, len(s))]
            rows.append({{"token_ids": s, "logprobs": lps}})
        json.dump(rows, open(out_p, "w"))
    if meta_p:
        json.dump({{"requested_backend": backend, "actual_fp8_backend": "HYPERGEMM" if backend == "hypergemm" else backend.upper()}}, open(meta_p, "w"))
    sys.exit(0)

# Delegate everything else (including REAL `e2e_vllm_verify.py verify` & `summarize-serve`) to real python!
rc = subprocess.run([{sys.executable!r}, *argv]).returncode
sys.exit(rc)
""",
        encoding="utf-8",
    )
    mock_py.chmod(mock_py.stat().st_mode | stat.S_IEXEC)
    return mock_py, mock_vllm, mock_lme


def test_e2e_shell_local_rehearsal_pass_resume_and_failures(tmp_path: Path):
    """End-to-end local rehearsal of `benchmarks/e2e_vllm_qwen3.sh` (PASS + checkpoint resume + 2 FAIL injections)."""
    # 1. PASS + Resume rehearsal
    mock_py, mock_vllm, mock_lme = _make_mock_cloud_bin(tmp_path / "mock_ok")
    out_root = tmp_path / "results_ok"
    env = os.environ.copy()
    env.update(
        {
            "RUN_ID": "rehearsal_pass",
            "OUT_ROOT": str(out_root),
            "SERVE_PORT": "18923",
            "SERVE_ROUNDS": "2",
            "SERVE_INPUT_LENS": "1024",
            "SERVE_CONCURRENCIES": "1 16",
            "SERVE_PROMPTS_C1": "2",
            "SERVE_PROMPTS_C16": "2",
            "SMOKE_SERVE_PROMPTS": "2",
            "WARMUP_PROMPTS": "1",
            "STAGES": "stage0_smoke,stage1_quality_ac,stage2_quality_b,stage3_quality_bf16,stage4_serve_bench,stage7_archive",
            "VLLM_NATIVE_PY": str(mock_py),
            "VLLM_HG_PY": str(mock_py),
            "VLLM_NATIVE_BIN": str(mock_vllm),
            "VLLM_HG_BIN": str(mock_vllm),
            "LM_EVAL_NATIVE_BIN": str(mock_lme),
            "LM_EVAL_HG_BIN": str(mock_lme),
        }
    )
    r_ok = subprocess.run(["bash", str(E2E_SH)], env=env, capture_output=True, text=True, check=False)
    assert r_ok.returncode == 0, f"Rehearsal PASS failed:\nSTDOUT:\n{r_ok.stdout[-1500:]}\nSTDERR:\n{r_ok.stderr[-1500:]}"

    run_dir = out_root / "rehearsal_pass"
    for st in ("stage0_smoke", "stage1_quality_ac", "stage2_quality_b", "stage3_quality_bf16", "stage4_serve_bench", "stage7_archive"):
        assert (run_dir / "checkpoints" / f"{st}.done").exists(), f"Missing checkpoint {st}"
    assert (run_dir / "quality" / "parity_C_vs_A.json").exists()
    assert (run_dir / "quality" / "parity_C_vs_B.json").exists()
    assert (run_dir / "quality" / "parity_C_bf16_atomic.json").exists()
    serve_sum = json.loads((run_dir / "serve" / "serve_summary.json").read_text())
    assert serve_sum["passed"] is True
    groups_in_summary = {r["group"] for r in serve_sum["summary"]}
    assert groups_in_summary == {"A_native_auto", "B_triton", "C_hypergemm_fp32_det"}
    assert (out_root / "hypergemm-cloud-rehearsal_pass.tar.gz").exists()
    assert (out_root / "hypergemm-cloud-rehearsal_pass.tar.gz.sha256").exists()

    # Re-run with SAME RUN_ID -> must resume cleanly (0 work re-executed, exits 0)
    r_resume = subprocess.run(["bash", str(E2E_SH)], env=env, capture_output=True, text=True, check=False)
    assert r_resume.returncode == 0
    assert "STAGE 1" not in r_resume.stdout

    # 2. Failure injection A: partial request failure in Stage 4 serve JSON -> MUST exit non-zero!
    mock_py2, mock_vllm2, mock_lme2 = _make_mock_cloud_bin(tmp_path / "mock_fail_serve", inject_fail_serve=True)
    env2 = env.copy()
    env2.update(
        {
            "RUN_ID": "rehearsal_fail_serve",
            "OUT_ROOT": str(tmp_path / "results_fail_serve"),
            "SERVE_PORT": "18924",
            "STAGES": "stage4_serve_bench",
            "VLLM_NATIVE_PY": str(mock_py2),
            "VLLM_HG_PY": str(mock_py2),
            "VLLM_NATIVE_BIN": str(mock_vllm2),
            "VLLM_HG_BIN": str(mock_vllm2),
        }
    )
    r_fail_s = subprocess.run(["bash", str(E2E_SH)], env=env2, capture_output=True, text=True, check=False)
    assert r_fail_s.returncode != 0
    assert not (tmp_path / "results_fail_serve" / "rehearsal_fail_serve" / "checkpoints" / "stage4_serve_bench.done").exists()

    # 3. Failure injection B: missing lm_eval output JSON in Stage 1 -> MUST exit non-zero (never skip PPL!)
    mock_py3, mock_vllm3, mock_lme3 = _make_mock_cloud_bin(tmp_path / "mock_fail_ppl", inject_empty_ppl=True)
    env3 = env.copy()
    env3.update(
        {
            "RUN_ID": "rehearsal_fail_ppl",
            "OUT_ROOT": str(tmp_path / "results_fail_ppl"),
            "STAGES": "stage1_quality_ac",
            "VLLM_NATIVE_PY": str(mock_py3),
            "VLLM_HG_PY": str(mock_py3),
            "LM_EVAL_NATIVE_BIN": str(mock_lme3),
            "LM_EVAL_HG_BIN": str(mock_lme3),
        }
    )
    r_fail_p = subprocess.run(["bash", str(E2E_SH)], env=env3, capture_output=True, text=True, check=False)
    assert r_fail_p.returncode != 0
    assert not (tmp_path / "results_fail_ppl" / "rehearsal_fail_ppl" / "checkpoints" / "stage1_quality_ac.done").exists()
