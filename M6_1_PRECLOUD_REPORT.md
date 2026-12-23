# HyperGEMM M6.1 Pre-Cloud Readiness Report

**Branch**: `rc/m6.1-pre-cloud` (branched from immutable `rc/m6-verification` @ `2c86e37`; `feat/sm120-fp8-v1` @ `295ad4b` and `main` @ `e2ba0a7` untouched).
**Core CUDA Library Status**: **100% FROZEN** — `git diff 3e10684 -- csrc/` is **empty** (zero CUDA kernel edits; M1–M4 performance measurements from `3e10684` / `e7cfad1` remain valid without re-running).

---

## 1. Summary of M6.1 Pre-Cloud Revisions

Every pre-rental action item from the external independent review (`HyperGEMM-M6-review.md`) has been implemented and verified locally on RTX 5060 Ti (SM120):

| # | Review Area | What Was Fixed / Added | Verification Evidence |
|---|---|---|---|
| **1** | **Three-Group E2E Comparison (`A / C / B` + optional `bf16_atomic`)** | Created two-venv deployment ([`scripts/cloud_deploy.sh`](scripts/cloud_deploy.sh): **unpatched** `venv_native` for Group A + patched `venv_hypergemm` for B/C) and phased resumable [`benchmarks/e2e_vllm_qwen3.sh`](benchmarks/e2e_vllm_qwen3.sh) executing A & C stop-gate first (`stage0_smoke`), then quality/PPL (`stage1`–`stage3`), interleaved multi-round serving (`conc ∈ {1, 16}`, `in ∈ {1024, 4096, 8192}`, `out=128`, `--no-enable-prefix-caching`, `--ignore-eos`, `--seed 0`, `stage4`), separate `nsys` GPU traces (`stage5`), `ncu` (`stage6`), and archival (`stage7`). | Local real `vLLM 0.35.0` A/B/C verification (§2) + full mock-CLI rehearsal of Stages 0–4 & 7 + checkpoint resume (`pytest tests/test_e2e_script.py`: **`10/10 PASS`**). |
| **2** | **Close All 3 Verifier Leaks + Hardening** | Rewrote [`benchmarks/e2e_vllm_verify.py`](benchmarks/e2e_vllm_verify.py) & updated [`python/hypergemm/adapters/vllm.py`](python/hypergemm/adapters/vllm.py):<br>1) Half-missing / empty paired args (`--cand-ppl ""`) & zero-check calls fail hard; unique per-run PPL dirs; `--require-ppl` + explicit `SKIPPED_UNVERIFIED`.<br>2) Teacher-forcing excludes ONLY `pos == 0` and enforces per-sequence coverage (`default 1.0`, rejecting `1/99` both-None); generator asserts `len(outs) == len(prompts)`; unified greedy `--max-tokens 128`.<br>3) Hit-log checks `(reduction_mode, deterministic)` **jointly on every record**, checks per-stage `run_id` & `stage`, supports `--expect-zero-hits` for baselines A/B.<br>4) Validates `vllm bench serve` & `throughput` JSON (`completed`, `failed == 0`, token counts, finite metrics) and aggregates multi-round summaries (`summarize-serve`). | Exact external-review **Appendix reproducer**: reproduced all 3 leaks on `2c86e37`, then verified **`4/4 PASS`** after fix (`valid: exit 0`, `empty PPL path: exit 1`, `1 of 99 comparable: exit 1`, `inconsistent backend flags: exit 1`). Added all cases to [`tests/test_e2e_script.py`](tests/test_e2e_script.py) (`10/10 PASS`). |
| **3** | **Clean Wheel Import & Dedicated Single-Shape NCU Profiler** | Fixed `sys.path.insert(0, ROOT/python)` wheel shadowing across all 6 `benchmarks/bench_*.py` + `scripts/sanitizer_smoke.py`; switched cloud install to `uv venv --seed` + `python -m pip` (no bare `pip`). Built standalone [`benchmarks/profile_ncu_targets.py`](benchmarks/profile_ncu_targets.py) (`cudaProfilerStart/Stop`, zero 4096³ warmup pollution), [`benchmarks/verify_ncu_export.py`](benchmarks/verify_ncu_export.py), and `--probe` / `--run-targets` / `--graph-profiling node` in [`benchmarks/profile_ncu.sh`](benchmarks/profile_ncu.sh). | Verified clean non-editable wheel import from unbuilt archive (`site-packages/hypergemm/_C...so`), verified `profile_ncu.sh --probe` exits `3` (`BLOCKED_BY_HOST_PERMISSION`) cleanly ([`ncu_probe_local.json`](docs/experiments/m6_1_precloud/ncu_probe_local.json)), and verified exact `cudaProfilerStart..Stop` kernel windows via `nsys` on all 4 targets (§3). |
| **4** | **Strengthened SM120 Racecheck Reproducer & Evidence Boundary** | Created [`scripts/repro_sm120_racecheck.cu`](scripts/repro_sm120_racecheck.cu) with distinguishable per-iteration/per-thread data (`kIters=6`), exact element-wise verification across all `128/128` outputs, `CUDA_CHECK` on every CUDA call, and a deliberate **missing-sync Negative Control** kernel (`--negative-control`). | [`repro_sm120_racecheck.log`](docs/experiments/m6_1_precloud/repro_sm120_racecheck.log) (§4). Conservatively labeled as **suspected SM120 tool false positive** until cross-checked on a newer Compute Sanitizer release. |

---

## 2. Local Real `vLLM 0.35.0` A / B / C & Real `Qwen3-30B-A3B` Single-Layer Verification

Executed from `cwd=/tmp` in two isolated virtual environments:
- **Unpatched native `vLLM 0.35.0`** (`vllm_native_venv`, created with `uv venv --seed`, **zero `hypergemm` installed**, `hypergemm_patch_present = false`)
- **Patched `vLLM 0.35.0` + non-editable `hypergemm` wheel** (`vllm_venv`, `hypergemm_patch_present = true`, `_C` loaded strictly from `site-packages`)

### 2.1 Real `Qwen3-30B-A3B` Single-Layer Dimensions (`E=128, top_k=8, H=2048, I=768`, `T=37` eager, `T=16` CG)

Artifacts: [`vllm_native_qwen3_A.json`](docs/experiments/m6_1_precloud/vllm_native_qwen3_A.json), [`vllm_patched_qwen3_ABC.json`](docs/experiments/m6_1_precloud/vllm_patched_qwen3_ABC.json), [`vllm_native_small_A.json`](docs/experiments/m6_1_precloud/vllm_native_small_A.json), [`vllm_patched_small_ABC.json`](docs/experiments/m6_1_precloud/vllm_patched_small_ABC.json).

| Group | Env | Actual Backend & Experts Class | Post-Load Weight Scale Format | `hg_calls` | `rel_l2` vs FP32-Scale Ref | `rel_l2` vs Unquant BF16 Ref | CG `T=16` Bitwise Eq |
|---|---|---|---|---:|---:|---:|---:|
| **A (`A_auto`)** | **Unpatched native** `vllm==0.35.0` | `DEEPGEMM` / `TritonOrDeepGemmExperts` (**branch = `DeepGemmExperts`**) | `torch.int32` (**lossy packed `UE8M0`**) | `0` | `7.984e-2` (`cos=0.99681`) | `8.145e-2` (`cos=0.99668`) | `True` |
| **A (`A_auto`)** | Patched `vllm==0.35.0` (equivalence proof) | **Identical**: `DEEPGEMM` / `TritonOrDeepGemmExperts` (`DeepGemmExperts`) | `torch.int32` (**identical**) | `0` | `7.984e-2` *(bit-identical to unpatched)* | `8.145e-2` | `True` |
| **B (`B_triton`)** | Forced `--moe-backend triton` | `TRITON` / `TritonExperts` | `torch.float32` (pow2 SwiGLU quant) | `0` | `6.444e-2` (`cos=0.99792`) | `6.706e-2` (`cos=0.99775`) | `True` |
| **C (`C_hypergemm`)** | Forced `--moe-backend hypergemm` (`fp32_det`) | `HYPERGEMM` / `HyperGemmFusedMoEExperts` | `torch.float32` (**exact FP32 end-to-end**) | `7` | **`2.332e-3`** (`cos=0.9999973`) | **`6.426e-2`** (`cos=0.99793`) | **`True`** (`rel_l2=0.0`) |
| **Optional (`C_bf16_atomic`)** | Opt-in `bf16_atomic` (`det=False`) | `HYPERGEMM` / `HyperGemmFusedMoEExperts` | `torch.float32` (BF16 atomic combine) | `7` | `4.039e-3` (`cos=0.9999918`) | `6.433e-2` (`cos=0.99793`) | `False` (`rel_l2=8.56e-4`, non-det atomic) |

*(Small layer `E=8, top_k=2, H=512, I=256` exhibited the identical backend resolution: Unpatched A = Patched A = `DEEPGEMM/DeepGemmExperts` `rel_l2=7.915e-2`, B = `TRITON` `6.417e-2`, C = `HYPERGEMM fp32_det` `2.383e-3`.)*

### 2.2 Separate `nsys` GPU Kernel Timelines on Real `Qwen3-30B-A3B` Single-Layer Request (`T=37`, Post-Warmup Only)

Captured with `nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop` strictly on the single post-warmup forward request (no warmup or CG-capture pollution):

- **Group A (`A_native_auto`, unpatched)** — [`nsys_qwen3_singlelayer_A_native_auto.csv`](docs/experiments/m6_1_precloud/nsys_qwen3_singlelayer_A_native_auto.csv):
  - Confirmed hybrid `TritonOrDeepGemmExperts` executed the **`DeepGemmExperts` (lossy `UE8M0`)** GPU path: `deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl` (`1104.5 µs` + `643.7 µs`), `_silu_mul_quant_fp8_packed_kernel` (`124.3 µs`), `deep_gemm::transpose_and_pack_fp32_into_ue8m0` (`3.3 µs`), `_fwd_kernel_ep_scatter/gather` (`12.9 µs`). Total GPU kernel time (`T=37`): **`1901.6 µs`**.
- **Group B (`B_triton`)** — [`nsys_qwen3_singlelayer_B_triton.csv`](docs/experiments/m6_1_precloud/nsys_qwen3_singlelayer_B_triton.csv):
  - Executed `fused_moe_kernel` (`880.8 µs` + `445.5 µs = 1326.3 µs`), `vllm::act_and_mul_kernel` (`4.1 µs`), `per_token_group_quant_8bit_register_kernel` (`3.6 µs`), `moe_sum_vec_kernel` (`3.6 µs`). Total GPU kernel time (`T=37`): **`1349.6 µs`**.
- **Group C (`C_hypergemm`, `fp32_det`)** — [`nsys_qwen3_singlelayer_C_hypergemm.csv`](docs/experiments/m6_1_precloud/nsys_qwen3_singlelayer_C_hypergemm.csv):
  - Executed `hypergemm::fc1_swiglu_quant_kernel<16,128,64>` (`878.1 µs`), `hypergemm::fc2_grouped_finalize_kernel<16,128,128,Mode=0>` (`442.1 µs`), `hypergemm::det_reduce_fp32_kernel` (`4.7 µs`), `hypergemm::quant_and_route_small_kernel` (`3.3 µs`) — **0 fallback kernels**. Total GPU kernel time (`T=37`): **`1335.6 µs`**.

**Key Pre-Cloud Takeaway**: Native `vLLM 0.35.0` on SM120 does **NOT** default to Triton; it defaults to vendored `DeepGEMM` with **lossy `UE8M0` scale conversion**, making Groups **A (`DEEPGEMM UE8M0`)**, **B (`TRITON`)**, and **C (`HYPERGEMM exact FP32`)** three genuinely distinct GPU paths. Single-layer `rel_l2` differences will NOT be extrapolated to full-model quality; full-model WikiText-2 PPL & teacher-forcing parity will be measured directly on cloud.

---

## 3. Single-Shape NCU Target Capture Window Verification (Zero Pollution)

Verified all 4 targets in [`benchmarks/profile_ncu_targets.py`](benchmarks/profile_ncu_targets.py) from the installed wheel (`site-packages/hypergemm/_C*.so`, zero source-tree shadowing) using `nsys --capture-range=cudaProfilerApi` (and `--cuda-graph-trace=node` matching `ncu --graph-profiling node`):

| Target | Kernels Captured Inside `cudaProfilerStart..Stop` | `verify_ncu_export.py` | Evidence CSV |
|---|---|---|---|
| `dense_4096` | `100.0%` (`1×` `dense_fp8_gemm_kernel<128,128,128>`) | **PASS** | [`ncu_window_nsys_dense_4096.csv`](docs/experiments/m6_1_precloud/ncu_window_nsys_dense_4096.csv) |
| `moe_qwen3_t4096` | `100.0%` HyperGEMM (`1×` each: `fc1_b_swiglu_quant`, `fc2_grouped_finalize`, `det_reduce_fp32`, `quant_1x128_bf16`, `route_*`) | **PASS** | [`ncu_window_nsys_moe_qwen3_t4096.csv`](docs/experiments/m6_1_precloud/ncu_window_nsys_moe_qwen3_t4096.csv) |
| `moe_qwen3_t16_eager` | `100.0%` HyperGEMM (`1×` each: `fc1_swiglu_quant`, `fc2_grouped_finalize`, `det_reduce_fp32`, `quant_and_route_small`) | **PASS** | [`ncu_window_nsys_moe_qwen3_t16_eager.csv`](docs/experiments/m6_1_precloud/ncu_window_nsys_moe_qwen3_t16_eager.csv) |
| `moe_qwen3_t16_cg` | `100.0%` HyperGEMM (`1×` each inside replayed CUDA Graph) | **PASS** | [`ncu_window_nsys_moe_qwen3_t16_cg.csv`](docs/experiments/m6_1_precloud/ncu_window_nsys_moe_qwen3_t16_cg.csv) |

---

## 4. Strengthened SM120 Racecheck Reproducer & Honest Evidence Boundary

Only `compute-sanitizer 2025.4.1.0` (CUDA `13.1.115`) is installed locally. Running [`scripts/repro_sm120_racecheck.cu`](scripts/repro_sm120_racecheck.cu) (`kIters=6`, distinguishable per-iteration/per-thread data, all `128/128` elements verified, `CUDA_CHECK` on every call; verbatim log [`repro_sm120_racecheck.log`](docs/experiments/m6_1_precloud/repro_sm120_racecheck.log)):

| Test Case | Element Verification (`128/128`) | `memcheck` | `synccheck` | `racecheck --racecheck-memcpy-async no` | Default `racecheck` |
|---|---:|---:|---:|---:|---:|
| **Positive 1 (`test_libcu` — NVIDIA official CCCL `cuda::memcpy_async` + `cuda::barrier`)** | `128/128` exact | `0 errors` | `0 errors` | `0 hazards` | **3 hazards** (`cp_async_shared_global.h:48`, SASS `ARRIVES.LDGSTSBAR.64.TRANSCNT`) |
| **Positive 2 (`test_ptx_acq` — PTX `cp.async.mbarrier.arrive.noinc`)** | `128/128` exact | `0 errors` | `0 errors` | `0 hazards` | **3 hazards** (`repro_sm120_racecheck.cu:105`, SASS `ARRIVES.LDGSTSBAR.64.ARVCNT`) |
| **Negative Control (`test_negative_missing_wait` — deliberate missing sync)** | *(deliberately racy)* | — | — | **6 hazards detected** | **6 hazards detected** |

**Explicit Evidence Boundary**:
- The positive reproducer + negative control provide strong evidence that the 19 default `racecheck` hazards in HyperGEMM's FC1 kernels are a **suspected SM120 `compute-sanitizer 2025.4.1.0` tool false positive** on unrolled `ARRIVES.LDGSTSBAR` ring buffers (identical to NVIDIA's own official CCCL `cuda::memcpy_async`).
- However, because no newer Compute Sanitizer release is locally available to cross-check default `racecheck`, this remains labeled **suspected false positive (pending cross-check on a newer Compute Sanitizer release)**, and `racecheck --racecheck-memcpy-async no` (`0 hazards`) is **not** equated to a full default `racecheck` pass.

---

## 5. Pre-Rental Go / No-Go Checklist

All pre-cloud items are **COMPLETE**:
- [x] `csrc/` unchanged vs frozen `3e10684` (`git diff 3e10684 -- csrc/` is empty).
- [x] Exact Appendix regression script passes `4/4`; `pytest tests/test_e2e_script.py` passes `10/10` (including full mock-CLI rehearsal of `e2e_vllm_qwen3.sh` PASS, checkpoint resume, partial serve failure, and missing PPL failure).
- [x] Clean non-editable wheel import non-shadowing verified from clean source tree (`uv venv --seed` + `python -m pip`).
- [x] Real `vLLM 0.35.0` A / B / C + `bf16_atomic` verified on real `Qwen3-30B-A3B` single-layer dimensions with separate `nsys` GPU kernel timelines.
- [x] All 4 single-shape NCU target capture windows verified via `nsys` + `verify_ncu_export.py`.
- [x] Updated [`CLOUD_RUNBOOK.md`](CLOUD_RUNBOOK.md) + one-click [`scripts/cloud_deploy.sh`](scripts/cloud_deploy.sh) + phased resumable [`benchmarks/e2e_vllm_qwen3.sh`](benchmarks/e2e_vllm_qwen3.sh) ready for immediate execution once cloud GPU is rented.
