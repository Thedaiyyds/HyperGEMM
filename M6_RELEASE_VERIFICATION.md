# HyperGEMM M6 Release Candidate Verification Report

**Verdict**: **READY FOR CLOUD GPU RENTAL (`GO`)** — All local correctness, sanitizer, packaging, real `vLLM 0.35.0` single-layer integration, release-hygiene, M1–M4 reproduction, and unified interleaved Fused MoE comparison gates passed on frozen Release Candidate code. Two cloud-only gates remain before public release / `main` merge: (1) full-model `Qwen/Qwen3-30B-A3B-FP8` `vLLM` end-to-end serving & quality verification (`fp32_det` + `bf16_atomic`), and (2) `ncu` hardware counter / Roofline capture on an environment where GPU performance counters are accessible.

---

## 1. Provenance, Branch State & Environment

| Item | Verified Value |
|---|---|
| Immutable pre-RC baseline | Branch `feat/sm120-fp8-v1` @ **`295ad4b`** (untouched) |
| M6 verification branch | **`rc/m6-verification`** (`main` untouched at `e2ba0a7`) |
| Frozen RC library commit | **`3e10684`** (all C++/CUDA/Python library code, wheel build, `ALL_SCHED=OFF/ON` pytest, Compute Sanitizer, local `vLLM 0.35.0` verification, and M1–M4 reproductions) |
| Unified MoE harness commit | **`e7cfad1`** (1-file harness-only fix in `benchmarks/bench_moe_unified.py` for FlashInfer `tune_max_num_tokens` ceiling & VRAM chunking; **zero diff** in `csrc/`, `python/`, `CMakeLists.txt`, `patches/`, `tests/` vs `3e10684`) |
| GPU & Driver | NVIDIA GeForce RTX 5060 Ti 16 GB (`SM 12.0`, `36 SMs`, `32 MiB` L2, `101,376 B` opt-in SMEM, `426.1 GB/s` empirical DRAM BW, `180 W` board TDP), Driver `595.112.07`, `RmProfilingAdminOnly: 1` |
| Build Toolchain | CUDA Toolkit `13.1.115` (`nvcc 13.1`, AOT `compute_120f/sm_120f`, `--use_fast_math` **OFF**), `g++ 15.2.0`, CMake `3.31.6`, Ninja `1.12.1` |
| Runtime & Baselines | Benchmark venv: PyTorch `2.15.0+cu132`, FlashInfer **`0.7.8`** (`78157a9d6116`), DeepGEMM `nv_dev` **`7292e7bd0ef3`** (lossy UE8M0, archived scratch stub for missing `libdw-dev`), CUTLASS **`39443ce4b67b`** |
| Isolated `vLLM` venv | **`vllm==0.35.0`**, `torch==2.14.0+cu130`, `flashinfer-python==0.7.6.post1`, non-editable `hypergemm-0.1.0.dev0` wheel |
| Profiler Toolchain | `compute-sanitizer 2025.4.1.0`, `nsys 2025.5.2`, `ncu 2025.4.1.0` (blocked non-root by `RmProfilingAdminOnly=1`) |

**Historical vs RC commit provenance**:
- M1 historical (`docs/experiments/m1_dense/bench_r3.csv`): `55a05ff` → **re-run on `3e10684`** (`docs/experiments/m6_rc/m1_dense_rc.csv`)
- M2 historical (`docs/experiments/m2_grouped/bench_grouped.csv`, `bench_masked_parity.csv`): `ca2fb85` → **re-run on `3e10684`** (`m2_grouped_rc.csv`, `m2_masked_parity_rc.csv`)
- M3 historical (`docs/experiments/m3_scheduler/bench_scheduler.csv`): `9b78f75` → **re-run on `3e10684`** (`m3_scheduler_rc.csv`)
- M4 historical (`docs/experiments/m4_fused_moe/bench_fused_moe.csv`): `bcb92b1` → **re-run on `3e10684`** (`m4_fused_moe_rc.csv`)
- Unified Interleaved Fused MoE: **newly executed on `e7cfad1`** (`unified_moe_comparison.csv` + `unified_moe_comparison.csv.meta.json`)

---

## 2. Correctness Verification Matrix (Frozen RC `3e10684`)

Numerical tolerances were **never relaxed** (`rel_l2 <= 5e-3` & `cos >= 0.9999` for `fp32_det` / dense / grouped; `0-ULP` SM120 audit vs legacy `QMMA.16832.F32`). A scale-invariance bug in `tests/ref.py:check_metrics` (hardcoded `1e-30` norm floor causing false `cos=0` on `1e-31` extreme-scale outputs) was fixed to FP64 unit-vector normalization without relaxing any threshold.

### 2.1 Real CUDA Bugs Caught & Fixed During M6 Verification

Two genuine defects were discovered by M6's stricter edge-case and sanitizer sweeps and fixed prior to freezing `3e10684`:

1. **`a_scale_eps == 0.0` / subnormal block `NaN` in `csrc/kernels/fused_moe_fp8.cu`**:
   - *Root cause*: Computing `inv_scale = 448.0f / fmaxf(amax, eps)` when `eps == 0.0f` and `amax == 0.0f` (or subnormal `< 2e-36f`) yielded `+inf`, producing `0.0f * (+inf) = NaN` in FP8 quantization across all 4 quantization sites (`quant_1x128_bf16_kernel`, `quant_and_route_small_kernel`, `fc1_swiglu_quant_kernel`, `fc1_b_swiglu_quant_kernel`).
   - *Fix*: Added `safe_fp8_inv_scale` / `safe_fp8_scale_elem` (`denom < 2e-36f ? 0.0f : 448.0f / denom`, matching `tests/ref.py`). Verified `0 B` spill, `25/25` `a_scale_eps=0` and subnormal tests PASS.
2. **`fc1` `empty_bar` WAR synchronization hazard in `csrc/kernels/fused_moe_fp8.cu`**:
   - *Root cause*: Caught by `compute-sanitizer --tool racecheck`: `fc1_swiglu_quant_kernel` and `fc1_b_swiglu_quant_kernel` arrived on `empty_bar` from warp-leader `lane == 0` (`8` arrivals) instead of all `256` MMA consumer threads, creating a theoretical WAR window between non-leader lanes finishing `ldmatrix` and producer warp-group `cp.async` overwriting the SMEM stage.
   - *Fix*: Changed `empty_bar` init/arrival count to `256` (all consumer threads arrive after completing `ldmatrix`). Verified `0 B` spill and `0%` latency regression.

### 2.2 Build, Packaging & Pytest Verification Matrix

| Check | Configuration | Result | Artifact / Evidence |
|---|---|---|---|
| **Clean non-editable `.whl`** | `git archive 3e10684` → `scripts/fetch_cutlass.sh` → `pip wheel --no-build-isolation --no-deps` → install into fresh isolated venv → **delete source tree** → run from `cwd=/tmp` | **PASS** (`978 KB` wheel; bundles `LICENSE` & `THIRD_PARTY_NOTICES.md`; `readelf -d _C*.so` has ONLY portable `RUNPATH: [$ORIGIN/../torch/lib]`; all 4 ops + **`122 passed, 2 skipped`** where the 2 skips are optional FlashInfer adapter tests absent from minimal venv) | [`clean_wheel_pytest.log`](docs/experiments/m6_rc/clean_wheel_pytest.log) |
| **Full pytest (`ALL_SCHED=OFF`)** | Default release CMake build (`-DHYPERGEMM_BUILD_TESTS=ON`, real `Qwen3-30B-A3B-FP8` layer-0 expert-0 weight slice enabled) | **PASS** — **`187 passed, 27 skipped`** (`26` skipped are `ALL_SCHED=ON`-only S1–S3 policy tests + `1` optional marker); `55` compiled entry points, **`0 B` spill stores/loads**, `0` `libtorch` symbols in `libhypergemm.a` | `csrc/`, `tests/` |
| **Full pytest (`ALL_SCHED=ON`)** | `-DHYPERGEMM_ENABLE_ALL_SCHEDULERS=ON -DHYPERGEMM_BUILD_TESTS=ON` (real `Qwen3-30B-A3B-FP8` weight slice enabled) | **PASS** — **`213 passed, 1 skipped`** (only `test_unsupported_policy_when_disabled`); `75` compiled entry points, **`0 B` spill stores/loads**, `0` `libtorch` symbols in `libhypergemm.a` | `csrc/`, `tests/` |
| **Edge-case suite (`tests/test_edge_cases.py`)** | All-zero activations/weights, extreme scales (`1e-18` to `1e18`), `a_scale_eps=0.0`, subnormal blocks, empty experts (`0` tokens / `1` active expert / `E=128`), extreme Zipf/all-to-one skew, unaligned `M`/`N`/`K` tails, `do_finalize=False`, `w1_order=up_gate/gate_up`, EP `local_expert_offset` | **PASS** — **`92 / 92 passed`** (included in totals above) | [`tests/test_edge_cases.py`](tests/test_edge_cases.py) |
| **E2E fault-injection suite (`tests/test_e2e_script.py`)** | Injects all 7 review defects into `benchmarks/e2e_vllm_verify.py` & `benchmarks/e2e_vllm_qwen3.sh` (mismatched greedy outputs, truncated length hidden by `zip`, `n_compared == 0` logprobs, missing/zero backend hits, wrong `reduction_mode`, `bf16_atomic` PPL regression, `|| true` grep check) | **PASS** — **`9 / 9 passed`** | [`tests/test_e2e_script.py`](tests/test_e2e_script.py) |
| **Real weight slice parity** | Real `Qwen/Qwen3-30B-A3B-FP8` layer-0 expert-0 FP8 weights & FP32 block scales (`T ∈ {1, 73, 197}`) | **PASS** (`rel_l2 = 1.66e-3`, `cos = 0.9999986`) | `tests/test_fused_moe.py` |

### 2.3 Compute Sanitizer Verification (`compute-sanitizer 2025.4.1.0`)

Executed via [`scripts/sanitizer_smoke.py`](scripts/sanitizer_smoke.py) with `ALL_SCHED=ON`, `K/H/I=512` (forcing multi-stage pipeline wrap-around across all 4 kernel families: Dense `V0..V5`, Grouped Contiguous static + `S1/S2/S3`, Grouped Masked, and Fused MoE all FC1/FC2 tiles + Stage-0 paths + all 3 reduction modes):

| Sanitizer Tool | Command | Result | Log |
|---|---|---|---|
| **`memcheck`** | `compute-sanitizer --tool memcheck --error-exitcode 1 python scripts/sanitizer_smoke.py` | **PASS — `0 errors`** | [`sanitizer_memcheck.log`](docs/experiments/m6_rc/sanitizer_memcheck.log) |
| **`synccheck`** | `compute-sanitizer --tool synccheck --error-exitcode 1 python scripts/sanitizer_smoke.py` | **PASS — `0 errors`** | [`sanitizer_synccheck.log`](docs/experiments/m6_rc/sanitizer_synccheck.log) |
| **`racecheck` (all SMEM RAW/WAR/WAW)** | `compute-sanitizer --tool racecheck --racecheck-memcpy-async no --error-exitcode 1 python scripts/sanitizer_smoke.py` | **PASS — `0 hazards displayed (0 errors, 0 warnings)`** | [`sanitizer_racecheck_no_memcpy_async.log`](docs/experiments/m6_rc/sanitizer_racecheck_no_memcpy_async.log) |
| **`racecheck` (default, with `memcpy-async` tracker)** | `compute-sanitizer --tool racecheck python scripts/sanitizer_smoke.py` | **0 errors** on Dense (`V0..V5`), Grouped Contiguous (`S0–S3`), Grouped Masked, and FC2; **19 reported hazards** in FC1 (`cp_async_cg_16` → `ldmatrix_x4`), **verified as a CUDA 13.1 SM120 `compute-sanitizer` tool false positive** (see note below) | [`sanitizer_racecheck_default.log`](docs/experiments/m6_rc/sanitizer_racecheck_default.log) |

> **Root-cause proof of default `racecheck` false positive on SM120**: In `fc1_swiglu_quant_kernel`, producer warp-group `cp.async.cg` writes are synchronized with consumer `ldmatrix` reads via `cp.async.mbarrier.arrive.noinc.shared::cta.b64` (compiled to SM120 SASS `ARRIVES.LDGSTSBAR.64.ARVCNT`) followed by `mbarrier.try_wait.parity`. To verify whether this was a kernel bug or a sanitizer bug, we compiled a minimal 25-line standalone CUDA reproducer using NVIDIA's own official CCCL `cuda::memcpy_async` + `cuda::barrier::arrive_and_wait()` on `sm_120f`; `compute-sanitizer 2025.4.1.0 --tool racecheck` reported the **exact same `Write (cp.async) vs Read` false-positive race** on NVIDIA's official CCCL barrier pattern because the sanitizer's SM120 `memcpy-async` tracker does not recognize `ARRIVES.LDGSTSBAR.64.ARVCNT` completion edges. All explicit shared-memory RAW/WAR/WAW hazards (including the real `empty_bar` WAR bug fixed in §2.1) were caught and cleared to **0 errors** under `--racecheck-memcpy-async no`.

---

## 3. Local Real `vLLM 0.35.0` Integration Verification (Non-Mock)

Installed real **`vllm==0.35.0`** (`torch==2.14.0+cu130`) into an isolated venv outside the repository, applied [`patches/vllm_register.diff`](patches/vllm_register.diff) (registers `"hypergemm"` in `vllm/config/kernel.py:InTreeMoEBackend` and `Fp8MoeBackend.HYPERGEMM` in `vllm/model_executor/layers/fused_moe/oracle/fp8.py`, with unquantized BF16 passthrough), installed the non-editable `hypergemm` `.whl`, and ran [`benchmarks/verify_local_vllm.py`](benchmarks/verify_local_vllm.py) from **`cwd=/tmp`**:

| Verification Item | Result | Evidence |
|---|---|---|
| CLI `--moe-backend hypergemm` (`EngineArgs`) & `KernelConfig(moe_backend="hypergemm")` | **PASS** | [`vllm_local_verify.json`](docs/experiments/m6_rc/vllm_local_verify.json) |
| Real `vLLM` `FusedMoEFactory` + `Fp8Config(weight_block_size=[128, 128])` Oracle dispatch | **PASS** — selected `Fp8MoeBackend.HYPERGEMM` / `HyperGemmFusedMoEExperts` (passed BF16 directly; zero silent fallback) | [`vllm_local_verify.json`](docs/experiments/m6_rc/vllm_local_verify.json) |
| Eager `T=37`, `E=8, k=2, H=512, I=256` (`fp32_det`) vs exact FP64 ref | **PASS** — `rel_l2 = 2.3498e-3`, `cos = 0.9999972` (**26× more accurate** than real `vLLM 0.35.0` `TritonExperts`, which had `rel_l2 = 6.2213e-2`, `cos = 0.9980631` due to power-of-2 SwiGLU quant scale rounding) | [`vllm_local_verify.json`](docs/experiments/m6_rc/vllm_local_verify.json) |
| CUDA Graph capture & replay (`T=16`) | **PASS** — **bitwise identical** (`rel_l2 = 0.0`, `cos = 1.0`) | [`vllm_local_verify.json`](docs/experiments/m6_rc/vllm_local_verify.json) |
| Opt-in `HYPERGEMM_VLLM_REDUCTION_MODE=bf16_atomic` | **PASS** — `rel_l2 = 2.4111e-3`, `cos = 0.9999971` | [`vllm_local_verify.json`](docs/experiments/m6_rc/vllm_local_verify.json) |
| Backend Hit-Log (`HYPERGEMM_VLLM_HIT_LOG`) | **PASS** — verified `total_calls = 7` (`fp32_det` + `bf16_atomic`), validated by `benchmarks/e2e_vllm_verify.py` | [`vllm_local_hits.jsonl`](docs/experiments/m6_rc/vllm_local_hits.jsonl) |
| **`nsys` GPU Kernel Proof** (zero fallback) | **PASS** — GPU trace captured actual HyperGEMM CUDA kernels: `fc1_swiglu_quant_kernel` (6×), `fc2_grouped_finalize_kernel<Fc2Mode=0>` (5×), `fc2_grouped_finalize_kernel<Fc2Mode=2>` (1×), `quant_and_route_small_kernel` (6×), `det_reduce_fp32_kernel` (5×); **0** Triton/CUTLASS fallback MoE kernels | [`vllm_local_nsys_kernels.csv`](docs/experiments/m6_rc/vllm_local_nsys_kernels.csv) |

---

## 4. Performance Reproduction & Regression Analysis (M1–M4 on `3e10684`)

All four milestone benchmarks were re-run on frozen RC commit **`3e10684`** (Cold L2 `128 MiB` flush, `BF16` output, median `p50`).

### 4.1 Regression Summary (Historical Milestone Commits vs Frozen RC `3e10684`)

| Suite | Matched Rows | Median Latency Delta (`rc vs hist`) | Range | Key Observation |
|---|---:|---:|---:|---|
| **M1 Dense** (`m1_dense_rc.csv` vs `bench_r3.csv`) | `70 / 70` | `+0.72%` | `-2.66%` to `+4.64%` (`+5.86%` on `FI M=1` `2 µs` jitter) | Untouched external baselines (`fi_cutlass_fp32` `+2.09%`, `deepgemm_ue8m0` `+1.10%` on `8192³`) shifted identically due to warmer continuous-run 180 W TDP clock droop (`2715 MHz`, `0x4` `SW_POWER_CAP`). |
| **M2 Grouped** (`m2_grouped_rc.csv` vs `bench_grouped.csv`) | `56 / 56` | `+1.18%` | `-1.09%` to `+2.80%` | Same TDP droop (`2482 MHz @ 180.0 W` at end of continuous M1→M2 run); `masked/contig` parity (`m2_masked_parity_rc.csv`): **`0.998×–1.000×`** (prefill) and **`1.050×`** (decode `m16_pad128`, vs historical `1.048×`). |
| **M3 Scheduler** (`m3_scheduler_rc.csv` vs `bench_scheduler.csv`) | `144 / 144` | **`-0.01%`** | `-1.03%` to `+0.97%` | **Exact reproduction** under steady-state TDP warmup + 3 interleaved rounds! `skew` (`n=15`): `auto=0.9999×`, `ramp_rt=1.0074×`, `two_bucket=0.9932×`, `hetero_l2=1.0200×` → G3 parsimony decision (`S0` default) unchanged. |
| **M4 Fused MoE** (`m4_fused_moe_rc.csv` vs `bench_fused_moe.csv`) | `72 / 72` | **`+0.57%`** (`+0.00%` on `mem_cg`/`mem`; `+1.2%` on `compute`) | `-0.52%` to `+2.30%` | Memory/decode rows are identical (`-0.52%` to `+0.33%`, e.g., `Qwen3-30B T=1 CG = 127.0 µs`, `Qwen3-235B T=16 CG = 5746.7 µs / 420.4 GB/s`), proving the M6 `a_scale_eps=0` and `fc1` `empty_bar` WAR fixes add **`~0%` kernel overhead**. |

### 4.2 M1 Dense FP8 GEMM Reproduction Table (`3e10684`, Cold L2 `128 MiB`)

| Shape | HyperGEMM MK (`µs`, IQR) | MK / KM `TF` | `FI CUTLASS` FP32 (`µs`, `TF`) | vs `FI FP32` | `DeepGEMM` (lossy UE8M0) | vs `DG UE8M0` |
|---|---:|---:|---:|---:|---:|---:|
| `sq_2048` | `128.0` (`2.1`) | `134.2 / 133.2` | `206.8` (`83.1`) | **`1.62×`** | `131.1` (`131.1`) | `1.024×` |
| `sq_4096` | `841.7` (`1.5`) | `163.3 / 162.1` | `1442.8` (`95.3`) | **`1.71×`** | `825.4` (`166.5`) | `0.981×` |
| `sq_8192` | `6939.0` (`45.5`) | `158.4 / 158.1` | `11426.8` (`96.2`) | **`1.65×`** | `6667.3` (`164.9`) | `0.961×` |
| `qwen3_qkv_M1` | `34.8` (`2.1`) | `0.6 / 0.6` | `36.9` (`0.6`) | `1.06×` | `43.0` (`0.5`) | `1.235×` |
| `qwen3_qkv_M16` | `34.8` (`1.9`) | `9.6 / 9.1` | `34.8` (`9.6`) | `1.00×` | `43.0` (`7.8`) | `1.235×` |
| `qwen3_qkv_M64` | `41.0` (`0.1`) | `32.8 / 32.8` | `41.0` (`32.8`) | `1.00×` | `46.1` (`29.1`) | `1.125×` |
| `qwen3_qkv_M256` | `59.3` (`2.0`) | `90.6 / 93.6` | `81.9` (`65.5`) | **`1.38×`** | `59.5` (`90.3`) | `1.003×` |
| `qwen3_qkv_M1024` | `149.5` (`0.8`) | `143.6 / 143.6` | `235.5` (`91.2`) | **`1.58×`** | `143.4` (`149.8`) | `0.959×` |
| `qwen3_qkv_M4096` | `554.9` (`1.0`) | `154.8 / 154.2` | `922.6` (`93.1`) | **`1.66×`** | `537.6` (`159.8`) | `0.969×` |
| `qwen3_235_qkv` | `1922.0` (`1.6`) | `160.9 / 154.7` | `3179.5` (`97.3`) | **`1.65×`** | `1823.7` (`169.6`) | `0.949×` |
| `dsv3_lin_M1024` | `682.0` (`1.2`) | `154.3 / 152.2` | `1119.2` (`94.0`) | **`1.64×`** | `644.6` (`163.2`) | `0.945×` |
| `dsv3_lin_M4096` | `1493.0` (`2.4`) | `161.1 / 156.4` | `2511.8` (`95.8`) | **`1.68×`** | `1428.5` (`168.4`) | `0.957×` |
| `mixtral_gup_M256` | `416.2` (`2.0`) | `144.5 / 142.5` | `651.2` (`92.3`) | **`1.56×`** | `419.9` (`143.2`) | `1.009×` |
| `mixtral_gup_M512` | `757.8` (`3.8`) | `158.7 / 154.3` | `1249.3` (`96.3`) | **`1.65×`** | `726.0` (`165.6`) | `0.958×` |

---

## 5. Unified Interleaved Fused MoE Comparison (`e7cfad1`, 24 Workloads × 4 Backends = 96 Rows)

Command: `python benchmarks/bench_moe_unified.py --rounds 3 --out docs/experiments/m6_rc/unified_moe_comparison.csv`
Raw artifacts: [`unified_moe_comparison.csv`](docs/experiments/m6_rc/unified_moe_comparison.csv), [`unified_moe_comparison.csv.meta.json`](docs/experiments/m6_rc/unified_moe_comparison.csv.meta.json).

**Strict Fairness Protocol**:
- **Identical inputs, weights, and routing**: Every backend starts from the **same `BF16` `hidden_states`** inside the timed region (`BF16 → BF16` end-to-end, including dynamic input quantization for `hypergemm_*`, `sm12x_dsfp8`, and `cudnn_frost_mxfp8`'s `prepare_activations`), the same source weights, and identical `topk_ids` / `topk_weights`.
- **Identical cache & timing**: Steady-state TDP warmup (`220×` `4096³` BF16 GEMM), `128 MiB` Cold L2 flush before every timed iteration, CUDA Event timing, and **3 interleaved rounds** (even forward, odd reversed) to cancel TDP clock drift.
- **Scale semantics strictly separated**: `hypergemm_fp32_det`, `hypergemm_bf16_atomic`, and `sm12x_dsfp8` all implement **exact FP32 block scales (`FP32_1x128_128x128`)**; `cudnn_frost_mxfp8` implements **lossy power-of-two `UE8M0` (`UE8M0_1x32_LOSSY`)**.
- **Per-case numerical parity**: Every single one of the **`96 / 96`** rows was verified on the actual timed output tensor (`parity_ok = 1` on `96/96`).
- **NVML telemetry across all 96 rows**: SM clock `2542–2842 MHz`, Board power `53.0–182.2 W`, Temp `51–71 °C`, Throttle reasons `0x0` (none) / `0x4` (`SW_POWER_CAP` on sustained `180 W` prefill).

### 5.1 Complete 24-Workload Performance & Numerical Table (Zero Cherry-Picking)

| Suite | Model | `T` | Dist | CG | `HG fp32_det` `µs` (`IQR`) | `HG bf16_at` `µs` (`IQR`) | `sm12x_dsfp8` `µs` (`IQR`) [FP32] | `frost_mxfp8` `µs` (`IQR`) [UE8M0] | `det` vs `sm12x` | `det` vs `frost` | `det` `TF` / `GB/s` | `rel_l2` vs FP32-Ref (`det` / `at` / `sm12x` / `frost`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `compute` | `qwen3_30b` | 4096 | `uniform` | 0 | **2951.3** (`6.1`) | 3033.1 (`5.6`) | 3816.1 (`3.7`) | 3491.2 (`5.6`) | **`1.293×`** | **`1.183×`** | `104.8` / `204.6` | `2.36e-3` / `4.03e-3` / `1.70e-2` / `9.08e-2` |
| `compute` | `qwen3_30b` | 4096 | `zipf_1.0` | 0 | 3541.2 (`7.7`) | **3453.4** (`11.3`) | 4518.7 (`38.4`) | 4664.7 (`6.2`) | **`1.276×`** | **`1.317×`** | `87.3` / `170.6` | `2.34e-3` / `4.02e-3` / `1.65e-2` / `9.09e-2` |
| `compute` | `qwen3_30b` | 8192 | `uniform` | 0 | 5655.6 (`36.0`) | **5642.8** (`17.4`) | 7647.2 (`4.2`) | 6859.0 (`43.0`) | **`1.352×`** | **`1.213×`** | `109.4` / `106.8` | `2.36e-3` / `4.06e-3` / `1.74e-2` / `9.22e-2` |
| `compute` | `qwen3_30b` | 8192 | `zipf_1.0` | 0 | 6210.9 (`12.4`) | **6109.2** (`11.8`) | 8260.6 (`24.7`) | 7779.7 (`46.1`) | **`1.330×`** | **`1.253×`** | `99.6` / `97.2` | `2.36e-3` / `4.05e-3` / `1.79e-2` / `9.21e-2` |
| `compute` | `qwen3_235b` | 4096 | `uniform` | 0 | 10051.2 (`68.0`) | **9992.2** (`20.0`) | 13945.0 (`16.1`) | 11728.7 (`23.2`) | **`1.387×`** | **`1.167×`** | `123.1` / `240.4` | `2.38e-3` / `4.04e-3` / `1.68e-2` / `9.10e-2` |
| `compute` | `qwen3_235b` | 4096 | `zipf_1.0` | 0 | 12664.5 (`27.5`) | **12386.3** (`20.0`) | 17549.9 (`138.2`) | 16354.9 (`14.1`) | **`1.386×`** | **`1.291×`** | `97.7` / `190.8` | `2.35e-3` / `4.05e-3` / `1.67e-2` / `9.08e-2` |
| `compute` | `dsv3_ep8` | 4096 | `uniform` | 0 | 5851.3 (`11.3`) | **5760.0** (`18.7`) | 9348.8 (`20.3`) | 6817.5 (`7.2`) | **`1.598×`** | **`1.165×`** | `123.3` / `240.8` | `2.45e-3` / `2.45e-3` / `1.76e-2` / `9.12e-2` |
| `compute` | `dsv3_ep8` | 4096 | `zipf_1.0` | 0 | 7781.1 (`15.6`) | **7620.1** (`17.1`) | 10367.0 (`452.5`) | 9058.6 (`8.7`) | **`1.332×`** | **`1.164×`** | `92.7` / `181.1` | `2.46e-3` / `2.46e-3` / `1.76e-2` / `9.08e-2` |
| `compute` | `dsv3_ep8` | 8192 | `uniform` | 0 | 11443.2 (`61.3`) | **11054.1** (`48.9`) | 17393.2 (`58.2`) | 13197.0 (`15.8`) | **`1.520×`** | **`1.153×`** | `126.1` / `123.2` | `2.45e-3` / `2.45e-3` / `1.65e-2` / `9.10e-2` |
| `compute` | `mixtral_8x7b` | 1024 | `uniform` | 0 | 5334.0 (`5.4`) | 5340.2 (`7.7`) | 12798.0 (`888.5`) | **5084.0** (`13.9`) | **`2.399×`** | `0.953×` | `135.3` / `264.2` | `2.45e-3` / `2.45e-3` / `1.75e-2` / `9.13e-2` |
| `compute` | `mixtral_8x7b` | 1024 | `zipf_1.0` | 0 | 6293.7 (`12.4`) | 6302.8 (`14.3`) | 13349.4 (`583.7`) | **5945.5** (`63.7`) | **`2.121×`** | `0.945×` | `114.7` / `223.9` | `2.44e-3` / `2.44e-3` / `1.75e-2` / `9.13e-2` |
| `compute` | `mixtral_8x7b` | 2048 | `uniform` | 0 | 10361.0 (`17.7`) | 10318.9 (`14.3`) | 25694.2 (`27.6`) | **9919.3** (`41.7`) | **`2.480×`** | `0.957×` | `139.3` / `136.0` | `2.46e-3` / `2.46e-3` / `1.67e-2` / `9.17e-2` |
| `compute` | `mixtral_8x7b` | 2048 | `zipf_1.0` | 0 | 11287.3 (`25.6`) | 11244.5 (`28.4`) | 25188.7 (`54.0`) | **10514.7** (`36.7`) | **`2.232×`** | `0.932×` | `127.8` / `124.9` | `2.47e-3` / `2.47e-3` / `1.64e-2` / `9.16e-2` |
| `mem_cg` | `qwen3_30b` | 1 | `uniform` | 1 | 124.9 (`2.0`) | 127.5 (`2.0`) | **112.6** (`2.0`) | 118.8 (`2.0`) | `0.902×` | `0.951×` | `0.6` / `302.2` | `2.43e-3` / `3.98e-3` / `1.09e-2` / `9.10e-2` |
| `mem_cg` | `qwen3_30b` | 4 | `uniform` | 1 | 407.6 (`2.6`) | 409.6 (`2.0`) | **397.5** (`2.0`) | 419.8 (`1.0`) | `0.975×` | **`1.030×`** | `0.7` / `370.5` | `2.35e-3` / `4.08e-3` / `1.55e-2` / `8.86e-2` |
| `mem_cg` | `qwen3_30b` | 16 | `uniform` | 1 | 1494.0 (`2.0`) | **1487.9** (`1.6`) | 1492.0 (`3.1`) | 1547.5 (`2.0`) | `0.999×` | **`1.036×`** | `0.8` / `404.3` | `2.36e-3` / `4.06e-3` / `1.51e-2` / `9.13e-2` |
| `mem` | `qwen3_30b` | 64 | `uniform` | 0 | 1501.7 (`1.9`) | **1497.6** (`3.7`) | 1500.2 (`2.8`) | 1565.7 (`2.6`) | `0.999×` | **`1.043×`** | `3.2` / `402.2` | `2.34e-3` / `4.02e-3` / `1.60e-2` / `9.11e-2` |
| `mem` | `qwen3_30b` | 256 | `uniform` | 0 | 1545.9 (`2.0`) | 1535.0 (`3.8`) | **1507.8** (`3.0`) | 1608.9 (`2.8`) | `0.975×` | **`1.041×`** | `12.5` / `390.7` | `2.35e-3` / `4.03e-3` / `1.55e-2` / `9.03e-2` |
| `mem` | `qwen3_30b` | 1024 | `uniform` | 0 | 1664.0 (`6.2`) | 1626.6 (`7.7`) | **1575.2** (`9.3`) | 1840.3 (`6.9`) | `0.947×` | **`1.106×`** | `46.5` / `363.0` | `2.36e-3` / `4.05e-3` / `1.56e-2` / `9.01e-2` |
| `mem_cg` | `qwen3_235b` | 16 | `uniform` | 1 | 5750.8 (`4.1`) | **5747.7** (`5.1`) | 5752.8 (`4.7`) | 5950.5 (`2.1`) | `1.000×` | **`1.035×`** | `0.8` / `420.1` | `2.36e-3` / `4.03e-3` / `1.53e-2` / `9.03e-2` |
| `mem` | `qwen3_235b` | 256 | `uniform` | 0 | 5878.4 (`2.6`) | 5901.8 (`5.6`) | **5877.7** (`8.4`) | 6114.7 (`5.1`) | `1.000×` | **`1.040×`** | `13.2` / `411.0` | `2.35e-3` / `4.04e-3` / `1.70e-2` / `9.20e-2` |
| `mem` | `qwen3_235b` | 1024 | `uniform` | 0 | **6236.3** (`8.4`) | 6319.1 (`36.9`) | 6351.9 (`18.8`) | 6683.1 (`5.4`) | **`1.019×`** | **`1.072×`** | `49.6` / `387.4` | `2.36e-3` / `4.01e-3` / `1.85e-2` / `9.13e-2` |
| `mem_cg` | `dsv3_ep8` | 16 | `uniform` | 1 | 3423.2 (`3.5`) | **3422.2** (`3.1`) | 3435.0 (`3.1`) | 3537.8 (`3.1`) | **`1.003×`** | **`1.033×`** | `0.8` / `411.7` | `2.43e-3` / `2.43e-3` / `1.73e-2` / `9.14e-2` |
| `mem` | `dsv3_ep8` | 512 | `uniform` | 0 | **3546.1** (`3.1`) | 3570.2 (`3.0`) | 3568.3 (`5.2`) | 3692.9 (`2.5`) | **`1.006×`** | **`1.041×`** | `25.4` / `397.4` | `2.45e-3` / `2.45e-3` / `1.72e-2` / `9.13e-2` |

### 5.2 Key Takeaways (Honest Wins & Non-Wins)

1. **Exact FP32-scale compute-bound prefill (13 / 13 rows)**: `HyperGEMM fp32_det` outperforms `sm12x_dsfp8` (identical FP32 semantics) by **`1.28×–1.60×`** on `Qwen3-30B`, `Qwen3-235B`, and `DSV3-EP8`, and **`2.12×–2.48×`** on `Mixtral-8x7B`, while simultaneously achieving **`4.5×–7.8×` lower numerical error** (`rel_l2 = 2.34e-3–2.47e-3`, `cos = 0.999997` vs `sm12x_dsfp8`'s `1.09e-2–1.85e-2`, `cos = 0.99983–0.99994`).
2. **Fair end-to-end comparison vs lossy `cudnn_frost_mxfp8` (`UE8M0`)**:
   - Once `cudnn_frost_mxfp8`'s dynamic BF16→MXFP8 `prepare_activations` + UE8M0 scale swizzling is properly timed inside the end-to-end `BF16 → BF16` boundary, **`HyperGEMM fp32_det` is `1.15×–1.32×` faster than `cudnn_frost_mxfp8` across all 9 Qwen3/DSV3 prefill workloads and `1.03×–1.11×` faster on 10/11 memory-bound workloads**, despite preserving exact FP32 scales (`rel_l2 = 2.35e-3` vs Frost's lossy **`8.86e-2–9.22e-2`**, i.e., `~9.1%` error vs exact FP32-scale reference).
   - **Non-win vs lossy UE8M0**: On `Mixtral-8x7B` (`I = 14336`, huge GEMMs dominating quant overhead) and `Qwen3-30B T=1 CG`, `cudnn_frost_mxfp8` is `4.3%–6.8%` faster than `HyperGEMM fp32_det` (`0.932×–0.957×`) because native hardware MXFP8 scaling avoids the `K=128` FP32 promotion step.
3. **Non-wins / ties vs `sm12x_dsfp8` on small/transitional decode (`mem_cg` / `mem`)**:
   - `Qwen3-30B T=1 CG`: `HyperGEMM fp32_det` is **`0.902×`** (`124.9 µs` vs `112.6 µs`, `+12.3 µs` extra kernel/routing overhead on `8` active experts).
   - `Qwen3-30B T=4 / T=256 / T=1024`: `0.975×`, `0.975×`, and `0.947×` (`bf16_atomic` narrows `T=1024` to `0.968×`, as `det_reduce_fp32_kernel` adds `~37 µs` at `M_i = 64`).
   - At `T ≥ 16` on `Qwen3-235B` and `DSV3-EP8` (DRAM-bound regime), `HyperGEMM` matches or slightly beats `sm12x_dsfp8` (`1.000×–1.019×`), reaching **`420.1 GB/s`** (`98.6%` of the `426.1 GB/s` empirical DRAM ceiling).

---

## 6. Cloud E2E Acceptance Script Hardening & Release Hygiene

- **All 7 review defects in `benchmarks/e2e_vllm_qwen3.sh` fixed** and verified by `9/9` fault-injection tests (`tests/test_e2e_script.py`):
  1. Zero `|| true` in acceptance checks; any failure exits non-zero.
  2. Greedy verification distinguishes common prefix, first token divergence, and output length mismatch (no silent `zip` truncation).
  3. Fixed-input teacher-forcing logprob parity fails hard when `n_compared == 0` (previously falsely reported `0.0` diff).
  4. Real `vllm serve` + `vllm bench serve` TTFT & TPOT/ITL measurement added across `input_len ∈ {1024, 4096, 8192}`.
  5. Mandatory `HYPERGEMM_VLLM_HIT_LOG` check verifies non-zero calls + expected `reduction_mode` & `deterministic` flag (blocks silent fallback).
  6. Mandatory `bf16_atomic` quality validation (teacher-forcing logprobs + greedy + WikiText-2 PPL delta `≤ 1%` vs Triton).
  7. `lm_eval` WikiText-2 check fails hard if missing or above threshold (no `|| true`).
- **Release hygiene verified**:
  - Verbatim official Apache-2.0 text (`202` lines, §§1–9 + Appendix) in [`LICENSE`](LICENSE).
  - [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) created and bundled in wheel via `MANIFEST.in` & `pyproject.toml`.
  - Repo-wide scan confirms **`0` personal host paths**, **`0` local scratch-directory references**, **`0` broken relative Markdown links**, and **`0` host `RUNPATH` entries** in built wheels.
  - [`README.md`](README.md) strictly separates Operator-Level, Layer-Level, and Cloud-Pending Full-Model Serving metrics.

---

## 7. Nsight Compute (`ncu`) Status & Ready-to-Run Commands

On the local RTX 5060 Ti workstation, `/proc/driver/nvidia/params` enforces `RmProfilingAdminOnly: 1`. Running `ncu 2025.4.1.0` non-root returns:

```text
==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.
For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM
```

Per policy, no `sudo` or system driver parameter modification was performed locally. On a cloud instance (or locally if the user chooses to grant `RmProfilingAdminOnly=0`), run [`benchmarks/profile_ncu.sh`](benchmarks/profile_ncu.sh) to capture Tensor Core active %, L2/DRAM throughput, Occupancy, Warp Stalls, and Roofline `.ncu-rep` files:

```bash
# 1. Dense 4096^3 FP8 GEMM (metrics table + full Roofline .ncu-rep)
NCU_KERNEL_NAME="regex:fp8_gemm" bash benchmarks/profile_ncu.sh \
  python3 -c "import torch, hypergemm; M=N=K=4096; a=torch.randn(M,K,device='cuda').to(torch.float8_e4m3fn); b=torch.randn(N,K,device='cuda').to(torch.float8_e4m3fn); sa=torch.ones(M,K//128,device='cuda'); sb=torch.ones(N//128,K//128,device='cuda'); [hypergemm.fp8_gemm_nt(a,b,sa,sb) for _ in range(6)]; torch.cuda.synchronize()"

NCU_SET=roofline NCU_OUT=ncu_dense_4096 NCU_KERNEL_NAME="regex:fp8_gemm" \
  bash benchmarks/profile_ncu.sh \
  python3 -c "import torch, hypergemm; M=N=K=4096; a=torch.randn(M,K,device='cuda').to(torch.float8_e4m3fn); b=torch.randn(N,K,device='cuda').to(torch.float8_e4m3fn); sa=torch.ones(M,K//128,device='cuda'); sb=torch.ones(N//128,K//128,device='cuda'); [hypergemm.fp8_gemm_nt(a,b,sa,sb) for _ in range(6)]; torch.cuda.synchronize()"

# 2. Fused MoE Prefill (Qwen3-30B T=4096) & Decode (Qwen3-30B T=16) Roofline + Warp Stalls
NCU_SET=roofline NCU_OUT=ncu_moe_qwen3_t4096 NCU_LAUNCH_SKIP=12 NCU_LAUNCH_COUNT=6 \
  bash benchmarks/profile_ncu.sh \
  python3 benchmarks/bench_moe_unified.py --backends hypergemm_fp32_det --suite compute --rounds 1 --cold-iters 2 --hot-iters 0 --out /tmp/ncu_tmp.csv

NCU_SET=roofline NCU_OUT=ncu_moe_qwen3_t16 NCU_LAUNCH_SKIP=12 NCU_LAUNCH_COUNT=6 \
  bash benchmarks/profile_ncu.sh \
  python3 benchmarks/bench_moe_unified.py --backends hypergemm_fp32_det --suite mem_cg --rounds 1 --cold-iters 2 --hot-iters 0 --out /tmp/ncu_tmp_mem.csv
```

---

## 8. Failures, Residual Risks & Cloud-Rental Readiness Verdict

| Category | Item | Severity | Mitigation / Gate |
|---|---|---|---|
| **Cloud-Pending Gate** | Full-model `Qwen/Qwen3-30B-A3B-FP8` `vLLM` serving (TTFT/TPOT/throughput/teacher-forcing logprobs/WikiText-2 PPL for `fp32_det` & `bf16_atomic`) | **Blocker for public release** | Run [`CLOUD_RUNBOOK.md`](CLOUD_RUNBOOK.md) on `1× RTX PRO 6000 Blackwell 96 GB` (`TP=1`) or `2× RTX 5090 32 GB` (`TP=2`). |
| **Cloud-Pending Gate** | `ncu` hardware counter / Roofline report (blocked locally by `RmProfilingAdminOnly=1`) | Medium | Run §7 commands on cloud machine (root/container with profiling enabled). |
| **Non-Winning Regime** | `Qwen3-30B T=1 CG` (`0.902×` vs `sm12x_dsfp8`), `T=1024` (`0.947×`), and `Mixtral` vs lossy `cudnn_frost_mxfp8` (`0.932×–0.957×`) | Low (documented) | Explicitly disclosed in §5 and `README.md`; `T=1` single-token decode can fuse Stage-0/FC2 in a future v1.1 optimization if cloud TPOT shows meaningful impact. |
| **Silicon Coverage** | `0-ULP` parity of `QMMA.SF(0x7F)` vs legacy `QMMA` is verified on SM120 (`RTX 5060 Ti`); untested on `SM121` (`DGX Spark` / `GB10`) | Low (documented) | Explicitly qualified as empirical SM120 evidence in `README.md` and `docs/architecture.md`; run `pytest tests/test_dense.py` on any new Blackwell SKU. |
| **Tool Limitation** | `compute-sanitizer 2025.4.1.0 --tool racecheck` reports 19 false positives on SM120 `ARRIVES.LDGSTSBAR.64.ARVCNT` | Low | Verified via official NVIDIA CCCL reproducer; `--racecheck-memcpy-async no`, `memcheck`, and `synccheck` all pass with **`0` errors**. |
| **`vLLM` Version Pin** | `patches/vllm_register.diff` targets `vllm==0.35.0` | Low | Pinned explicitly in [`CLOUD_RUNBOOK.md`](CLOUD_RUNBOOK.md); re-verify patch context if bumping `vLLM`. |

### Final Verdict: **GO for Cloud Blackwell GPU Rental**

Every local verification criterion has passed with zero correctness failures, zero memory/sync/SMEM-race errors, verified non-editable wheel portability, real `vLLM 0.35.0` GPU execution proof, and fair interleaved unified MoE evidence demonstrating **`1.28×–2.48×` prefill speedup over `sm12x_dsfp8` (same FP32 semantics)** and **`1.15×–1.32×` end-to-end speedup over lossy `cudnn_frost_mxfp8` on Qwen3/DSV3 prefill** at **`4.5×–38×` tighter numerical fidelity**. The project is ready to proceed to cloud execution following [`CLOUD_RUNBOOK.md`](CLOUD_RUNBOOK.md).
