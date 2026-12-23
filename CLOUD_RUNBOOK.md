# HyperGEMM Cloud Verification Runbook (Blackwell SM120, M6.1)

One-page executable runbook to take a **fresh Blackwell SM120 cloud Linux GPU instance** from bare OS to full **3-group (`A / C / B` + optional `bf16_atomic`)** end-to-end `vLLM` serving & quality verification (`Qwen/Qwen3-30B-A3B-FP8`) plus verified single-shape `ncu` Roofline profiling — with **early budget stop-gates, stage checkpoints, failure recovery, and SHA-256 archival**.

---

## 1. Hardware Sizing, Pinned Versions, Disk & Time Budget

`Qwen/Qwen3-30B-A3B-FP8` exact HF safetensors = **`30.217 GiB`** (`+ 1.8–3.0 GiB` runtime/KV cache). **A single 32 GB RTX 5090 is INSUFFICIENT.**

| Option | GPU Hardware | `TP` | Notes |
|---|---|---:|---|
| **Option A (Recommended)** | **`1× NVIDIA RTX PRO 6000 Blackwell 96 GB`** (`SM 12.0`) | `1` | Clean single-GPU serving (`max_model_len=9216`, `conc=16`) + clean `ncu` profiling |
| **Option B (Fallback)** | **`2× NVIDIA RTX 5090 32 GB`** (`SM 12.0`) | `2` | `~15.1 GiB` weights/GPU; run Stage 6 `ncu` with `CUDA_VISIBLE_DEVICES=0` |

| Resource / Component | Pinned Requirement |
|---|---|
| OS / Driver / CUDA | Ubuntu 22.04/24.04 `x86_64`, Driver `≥ 570`, CUDA `13.1` (`sm_120f`; `cloud_deploy.sh` auto-falls back to `120a` on CUDA `13.0`) |
| Virtual Environments (`uv venv --seed`, `python -m pip` only — **no bare `pip`**) | **`$WORKDIR/venv_native`**: **UNPATCHED** `vllm==0.35.0` (Group A only; zero `hypergemm` installed)<br>**`$WORKDIR/venv_hypergemm`**: `vllm==0.35.0` + non-editable `hypergemm` `.whl` + `patches/vllm_register.diff` (Groups B, C, `bf16_atomic`, NCU) |
| CUTLASS / Eval | `NVIDIA/cutlass @ 39443ce4b67b` (sparse `include/`), `lm-eval>=0.4.8`, `hf_transfer`, `pytest>=8.0` |
| **Disk Budget** | **`≥ 120 GB` volume (`≥ 100 GB` free)**: model `~33 GB` + 2 venvs `~24 GB` (hardlinked via `uv` cache: `~16 GB` actual) + caches/traces/archive `~10 GB` + headroom |
| **Time Budget** | **`~65–95 min` total**: Deploy & Qwen3 single-layer smoke (`10–15 min`) → Model download (`5–10 min`) → Stage 0 Stop-Gate (`5–8 min`) → Stages 1–3 Quality/PPL (`18–25 min`) → Stage 4 Interleaved Serving (`20–28 min`) → Stages 5–7 `nsys`/`ncu`/Archive (`7–10 min`) |

---

## 2. One-Page Quickstart Commands (Copy-Paste Ready)

```bash
# 0. Stage repository on fresh cloud VM (clone or unpack archive at branch rc/m6.1-pre-cloud)
export WORKDIR="$HOME/hypergemm_cloud"
export REPO_DIR="$WORKDIR/HyperGEMM"
export MODEL="Qwen/Qwen3-30B-A3B-FP8"
export TP=1                          # Set TP=2 for 2x RTX 5090 32 GB
export RUN_ID="cloud_$(date +%Y%m%d_%H%M%S)"
# Optional: pin exact Hugging Face model commit SHA:
# export MODEL_REVISION="<hf_commit_sha>"

# 1. One-click deployment (creates venv_native + venv_hypergemm via `uv venv --seed`,
#    builds non-editable wheel via `python -m pip`, patches ONLY venv_hypergemm,
#    runs Qwen3-30B single-layer A/B/C smoke BEFORE 30GB download, probes ncu, downloads model)
bash "$REPO_DIR/scripts/cloud_deploy.sh"

# 2. BUDGET STOP-GATE FIRST (Stage 0 ONLY: short + 1 long 4096 request on Native A & Default C)
#    Verify real GPU calls, valid outputs, and sane timing BEFORE spending GPU hours on full sweep!
STAGES="stage0_smoke" \
  WORKDIR="$WORKDIR" MODEL="$MODEL" TP="$TP" RUN_ID="$RUN_ID" \
  bash "$REPO_DIR/benchmarks/e2e_vllm_qwen3.sh"

# Inspect Stage 0 results before scaling up:
cat "$WORKDIR/results/$RUN_ID/meta/smoke_meta_A.json"
cat "$WORKDIR/results/$RUN_ID/meta/smoke_meta_C.json"
cat "$WORKDIR/results/$RUN_ID/serve/serve_A_native_auto_in4096_c1_r0.json"
cat "$WORKDIR/results/$RUN_ID/serve/serve_C_hypergemm_fp32_det_in4096_c1_r0.json"

# 3. Full phased verification (automatically skips completed stage0_smoke via checkpoints!)
WORKDIR="$WORKDIR" MODEL="$MODEL" TP="$TP" RUN_ID="$RUN_ID" \
  bash "$REPO_DIR/benchmarks/e2e_vllm_qwen3.sh"
```

---

## 3. Experimental Design: Three Groups (`A / C / B`) + Separate `bf16_atomic`

All groups run the **same model, revision, request manifest (`prompts_quality.json`), `seed=0`, `--no-enable-prefix-caching`, `--max-model-len 9216`, `--max-num-seqs 64`, `--ignore-eos`**, and **output length `128`** (matching greedy `--max-tokens 128`):

| Group | Environment | CLI Flag | Verified Local SM120 Behavior (`vLLM 0.35.0`) |
|---|---|---|---|
| **Group A (`A_native_auto`)** | **`venv_native`** (100% **UNPATCHED**, zero `hypergemm`) | *(omitted)* | Selects `DEEPGEMM` (`TritonOrDeepGemmExperts` → `DeepGemmExperts`), converts FP32 scales at load to **lossy packed `UE8M0` (`int32`)**. Explicitly recorded in `meta/` & Stage 5 `nsys` trace. |
| **Group C (`C_hypergemm_fp32_det`)** | **`venv_hypergemm`** | `--moe-backend hypergemm` (`fp32_det`, `deterministic=1`) | **Exact FP32 block scales end-to-end**, bitwise-deterministic CG replay, verified via per-stage `RUN_ID`/`STAGE` hit-log + Stage 5 `nsys`. |
| **Group B (`B_triton`)** | **`venv_hypergemm`** | `--moe-backend triton` | `TritonExperts` (FP32 weight scales + power-of-2 SwiGLU intermediate quant), verified 0 HyperGEMM hits. |
| **Optional (`C_bf16_atomic`)** | **`venv_hypergemm`** | `--moe-backend hypergemm` (`bf16_atomic`, `deterministic=0`) | Isolated in **Stage 3** only (non-deterministic BF16 atomic reduction); evaluated separately on Greedy, Teacher-Forcing, and WikiText-2 PPL. |

> **Important reporting discipline**: Because Group A (`DEEPGEMM`) converts scales to **lossy `UE8M0`**, Group B (`TRITON`) uses power-of-2 SwiGLU quant, and Group C (`HYPERGEMM`) preserves **exact FP32 scales**, **report lossy-format accuracy, exact-FP32 parity (C vs B), WikiText-2 PPL (A vs B vs C vs `bf16_atomic`), and default serving latency/throughput separately**. No mandatory performance win-condition is imposed.

---

## 4. Phased Execution, Stop Conditions, Failure Recovery & Archival

### 4.1 Stage Map & Budget Stop Conditions

| Stage | Scope | Budget Stop Condition (Halt & Investigate Immediately If Triggered) |
|---|---|---|
| **`stage0_smoke`** | Group A (unpatched) + Group C (`fp32_det`): 1 short greedy + 1 long (`4096`) serve check | Non-zero exit, Group C `0` hits / wrong mode, Group A `> 0` HyperGEMM hits, OOM, or `failed > 0` |
| **`stage1_quality_ac`** | Group A & C: shared 4-prompt Greedy (`128` tok) + fixed-input TF (`100%` coverage at `pos ≥ 1`) + WikiText-2 PPL (`limit=64`) | Script failure, missing PPL JSON, `< 100%` TF coverage, or C PPL regression `> 1%` *(Note: if Group A's lossy `UE8M0` causes C-vs-A greedy/TF divergence while C's PPL is equal or better than A, inspect `parity_C_vs_A.json` and resume at `stage2_quality_b`!)* |
| **`stage2_quality_b`** | Group B (`triton`) Greedy + TF + WikiText-2 PPL + strict **C vs B** parity gate | Any C vs B TF/PPL/coverage/hit-log failure |
| **`stage3_quality_bf16`** | Separate optional `bf16_atomic` quality gate (Greedy + TF + PPL) | Failure blocks promoting `bf16_atomic` beyond opt-in (does not invalidate default `fp32_det`) |
| **`stage4_serve_bench`** | **Interleaved 2-round** `vllm bench serve`: `A, C, B` (r1) & `B, C, A` (r2); `conc ∈ {1, 16}` × `in ∈ {1024, 4096, 8192}` × `out=128`; warmup `4` reqs; every round JSON verified (`failed == 0`, `completed == expected`) | Any partial request failure (`failed > 0`), OOM, or server crash. Note: `SERVE_PROMPTS_C1=16` is fast; pass `SERVE_PROMPTS_C1=32` if reporting p99 tail latency at `c=1` (`summarize-serve` marks `tail_latency_stable: completed >= 30`). |
| **`stage5_trace_proof`** | **Separate** `nsys` GPU kernel timelines on real `Qwen3-30B` single layer (post-warmup real request ONLY, strictly separate from Stage 4 timing!) | Group C missing `fc1_*swiglu_quant_kernel` or `fc2_grouped_finalize_kernel` |
| **`stage6_ncu_profile`** | Preflight `ncu --probe` → verified single-shape Roofline (`dense_4096`, `moe_qwen3_t4096`, `moe_qwen3_t16_eager`, `moe_qwen3_t16_cg`) using `--profile-from-start off --graph-profiling node` + `verify_ncu_export.py` | If host blocks counters (`ERR_NVGPUCTRPERM`, exit `3`), marks `ncu/stage6_status.json = UNAVAILABLE_ON_HOST` and **preserves all Stages 0–5 results**! |
| **`stage7_archive`** | Packages `$WORKDIR/results/$RUN_ID` into `hypergemm-cloud-${RUN_ID}.tar.gz` + `.sha256` | Download tarball & `.sha256` **before** terminating cloud VM! |

### 4.2 Failure Recovery & Resuming Interrupted Runs

Every completed stage (and every per-group per-round sub-step in Stage 4, e.g., `stage4_A_native_auto_r1.done`) writes a timestamp marker in `$WORKDIR/results/$RUN_ID/checkpoints/`.

```bash
# Resume from the exact failed stage (already-completed stages/rounds are skipped automatically):
WORKDIR="$WORKDIR" MODEL="$MODEL" TP="$TP" RUN_ID="$RUN_ID" \
  bash "$REPO_DIR/benchmarks/e2e_vllm_qwen3.sh"

# Re-run ONLY a specific stage (delete its checkpoint first):
rm -f "$WORKDIR/results/$RUN_ID/checkpoints/stage4_serve_bench.done"
STAGES="stage4_serve_bench,stage7_archive" \
  WORKDIR="$WORKDIR" MODEL="$MODEL" TP="$TP" RUN_ID="$RUN_ID" \
  bash "$REPO_DIR/benchmarks/e2e_vllm_qwen3.sh"

# Download final archive before terminating VM:
ls -lh "$WORKDIR/results/hypergemm-cloud-${RUN_ID}.tar.gz"*
```

---

## 5. Pre-Rental & Post-Cloud Gate Checklists

### Pre-Rental Readiness Checklist (Verified Locally on M6.1 `rc/m6.1-pre-cloud`)
- [x] Core CUDA library (`csrc/`) frozen at `3e10684` (0 diff vs audited M6 RC).
- [x] All 3 external-review verifier leaks closed & exact Appendix regression script passes `4/4`.
- [x] Wheel import non-shadowing verified from clean source archive (`hypergemm.__file__` & `_C` strictly in `site-packages`); `uv venv --seed` + `python -m pip` enforced in `scripts/cloud_deploy.sh`.
- [x] Single-shape NCU profiler (`profile_ncu_targets.py` + `verify_ncu_export.py`) verified via `nsys --capture-range=cudaProfilerApi` across all 4 targets (`dense_4096`, `moe_qwen3_t4096`, `moe_qwen3_t16_eager`, `moe_qwen3_t16_cg`) with `0` warmup pollution.
- [x] Real `vLLM 0.35.0` A / B / C + `bf16_atomic` verified locally on BOTH small and real **`Qwen3-30B-A3B` (`E=128, top_k=8, H=2048, I=768`)** dimensions, with unpatched native `vLLM` Group A parity and separate `nsys` GPU kernel timelines.
- [x] Full local rehearsal of `benchmarks/e2e_vllm_qwen3.sh` (PASS + checkpoint resume + partial-failure & missing-PPL fault injection) passed `10/10` in `pytest tests/test_e2e_script.py`.

### Post-Cloud Release Checklist (Before Merging `main` or Publishing)
- [ ] `stage0_smoke` through `stage5_trace_proof` and `stage7_archive` exited `0` and tarball `.sha256` verified locally.
- [ ] `deploy_env.json` & `model_snapshot.json` record exact GPU, Driver, CUDA, `vllm`, `torch`, `flashinfer`, `hypergemm._C`, and HF model revision SHA.
- [ ] `quality/parity_C_vs_B.json` `"passed": true`, `global_coverage == 1.0`, WikiText-2 PPL delta `≤ 1%`, and `C_bf16_atomic` evaluated separately in `quality/parity_C_bf16_atomic.json`.
- [ ] `serve/serve_summary.json` `"passed": true`, `failed_total == 0`, reporting Group A (`DEEPGEMM`), Group B (`TRITON`), and Group C (`HYPERGEMM`) TTFT/TPOT/throughput honestly across `c=1, 16` and `in=1024, 4096, 8192`.
- [ ] `traces/trace_verify_C.json` `"passed": true` AND Group A's actual GPU kernel branch documented.
- [ ] `ncu/` either `"status": "VERIFIED"` (all 4 `ncu_*.verify.json` passed) OR explicitly recorded as `UNAVAILABLE_ON_HOST` without losing serving data.
