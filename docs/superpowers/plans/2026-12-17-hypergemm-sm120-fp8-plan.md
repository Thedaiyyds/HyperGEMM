# HyperGEMM SM120 FP8 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (with independent requesting-code-review subagent gates after each milestone) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify `HyperGEMM`, a standalone CUDA C++/Inline PTX SM120/SM121 operator library delivering exact FP32-scale DeepSeek-style Block FP8 (`E4M3FN`, `1×128 / 128×128`) Dense GEMM, Ragged/Masked Grouped GEMM, and Routing-Aware Fused MoE with `TORCH_LIBRARY` bindings and thin `vLLM` / `FlashInfer` adapters.

**Architecture:** Two-target decoupled build: `libhypergemm.a` (pure C++17 + CUDA, zero `libtorch` dependency, compiled by `nvcc 13.1` with small-set AOT `compute_120f/sm_120f` and only 5 pinned CUTLASS/CuTe leaf headers) linked into `_C.so` (`g++` against the active PyTorch `libtorch`, exposing `TORCH_LIBRARY(hypergemm)`). All kernels share a warp-specialized SM120 `QMMA.SF(0x7F)` mainloop (`384` threads = `128` prod @ `40r` + `256` math @ `232r`, `K=128` FP32 promotion, runtime `sm_count`/`l2_bytes` parameterization, zero hot-path CPU sync).

**Tech Stack:** CUDA Toolkit `13.1.115` (`nvcc`, `cuobjdump`, `nsys`, `ncu`), C++17 (`g++ 15.2.0`), CMake `4.5.1` + Ninja, CUTLASS `39443ce4b67b` (leaf headers only), PyTorch `2.15.0+cu132`, Python `3.12`, `pytest`, `FlashInfer 0.7.8` (baseline & adapter target), `vLLM@8d681637ea60` (adapter target).

**Spec:** `docs/superpowers/specs/2026-12-17-hypergemm-sm120-fp8-design.md` (v1.2, approved).

## Global Constraints

- Exact FP32 scale semantics (`1×128` activation, `128×128` weight, `E4M3FN`): **never** cast to `UE8M0`, never silently re-quantize weights, never drop/round Top-K routed tokens.
- `--use_fast_math` MUST remain OFF globally; all AOT kernels build with `-lineinfo -Xptxas=-v` and target `0 B` mainloop `lmem` spill.
- Target architecture: `-gencode arch=compute_120f,code=sm_120f` (fallback to `sm_120a` if runtime fails on `sm_120f`; `sm_121a` opt-in via `-DHYPERGEMM_CUDA_ARCHS`).
- Runtime-parameterized `sm_count` and `l2_bytes` via `cudaDeviceGetAttribute`; **zero** hardcoded `36` or `188` in kernels/schedulers.
- Alignment: `K % 128 == 0`, `N % 128 == 0`, `H % 128 == 0`, `I % 128 == 0`; non-aligned inputs raise explicit `TORCH_CHECK` / error status (no silent fallback).
- Zero `cudaStreamSynchronize`, `cudaMemcpyDtoH`, or `cudaMalloc` on the hot path; PyTorch scratch uses `at::empty` (`CUDACachingAllocator`); pure C++ API takes caller-owned `(void* workspace, size_t workspace_bytes)`.
- `fused_moe_fp8` defaults to **`deterministic=True`** (FP32 `top_k` reduction, `rel_l2 ≤ 5e-3, cos_sim ≥ 0.9999`); `bf16_atomic` is opt-in only until M5 model-quality validation (`rel_l2 ≤ 1.2e-2` vs FP32, `≤ 5e-3` vs BF16 sequential). Never relax tolerances to pass tests.
- Performance gates (`G1`, `G2`, `G3`, `G4a–d`) trigger autonomous multi-round Profiling & optimization (stop-loss: 3 consecutive rounds `< 2%` gain without a new hypothesis); only escalate if the core technical route is proven infeasible.
- No paid ops, no `sudo`/system edits, no remote push/PR without separate user approval. Do not commit `.venv`, `build/`, `third_party/cutlass/`, `.nsys-rep`, `.ncu-rep`, or large binaries/checkpoints.

## Review Focus

1. **Square scale-tensor ambiguity (`M == K//128` or `N == K`)**: `[M, K//128]` and `[K//128, M]` share shape & stride `(16, 1)` when `M=16, K=2048`; pinned by explicit `a_scale_layout` / `b_scale_layout` / `w_scale_layout` tests in Tasks 2 & 4.
2. **Ragged grouped `A` tail cross-expert NaN & zero-token experts**: expert `e` tail reads into expert `e+1`'s row 0 (possibly containing `0x7F` NaN), or `m_i == 0` with `m_offsets[E] < M_cap` (CUDA Graph fixed buffer); pinned by adversarial NaN + empty-expert + `m_offsets[E] < M_cap` tests in Task 4.
3. **`M` non-multiple of `BM` & `M=0` / `M=1` / `M=17` / `M=129`**: epilogue store predication must never write OOB or corrupt adjacent rows when `out` is a sub-slice; pinned in Tasks 2 & 4.
4. **Non-local / `-1` EP `topk_ids` & tokens with zero local experts**: rows with 0 local experts must emit exact `0.0` when `do_finalize=True` (without leaving stale `out` garbage), and `do_finalize=False` must preserve exact flattened slot `s = t * top_k + k`; pinned in Task 6.
5. **CUDA Graph capture/replay with changing `m_offsets` / `topk_ids` / `masked_m` contents**: replay with mutated device-side routing metadata (same tensor shapes/addresses, different active experts & counts, including all-zero) must produce exact updated outputs with zero `cudaMalloc`/sync; pinned in Tasks 4, 5, 6.

## File Structure

- `LICENSE`, `.gitignore`, `README.md`, `CMakeLists.txt`, `pyproject.toml`, `scripts/fetch_cutlass.sh`
- `csrc/include/hypergemm/`: `types.h` (status, layout/policy enums, `DeviceProps`), `hypergemm.h` (pure C++ launch + `*_workspace_bytes` APIs)
- `csrc/runtime/device_props.cpp`: cached `cudaDeviceGetAttribute` (`sm_count`, `l2_bytes`, `cc_major/minor`) + `workspace_bytes` + `cuTensorMapEncodeTiled` 2D/3D/gather4 helpers
- `csrc/kernels/`: `ptx_sm120.cuh` (TMA, `mbarrier`, `setmaxnreg`, `ldmatrix`, `QMMA.SF(0x7F)`, `BF16x2` atomic), `swizzle_sm120.cuh`, `mainloop_fp8_sm120.cuh`, `scheduler_sm120.cuh` (`S0/S1/S2/S3`), `dense_fp8_gemm.cu`, `grouped_fp8_gemm.cu`, `fused_moe_fp8.cu`, `legacy_qmma_ref.cu` (test-only `0-ULP` reference compiled behind `-DHYPERGEMM_BUILD_TESTS=ON`)
- `csrc/bindings/torch_ops.cpp`: `TORCH_LIBRARY(hypergemm, ...)` calling `hypergemm::*`
- `python/hypergemm/`: `__init__.py`, `ops.py`, `adapters/vllm.py`, `adapters/flashinfer.py`
- `patches/vllm_register.diff`
- `tests/`: `ref.py`, `test_dense.py`, `test_grouped.py`, `test_scheduler.py`, `test_fused_moe.py`, `test_adapters.py`
- `benchmarks/`: `common.py` (L2 flush, CUDA event cold/hot, CUDA Graph, NVML clock/throttle), `bench_dense.py`, `bench_grouped.py`, `bench_scheduler.py`, `bench_fused_moe.py`, `profile_ncu.sh`
- `docs/`: `superpowers/{specs,plans}/`, `architecture.md`, `experiments/{phase1,phase2,prespec,m1_dense,m2_grouped,m3_scheduler,m4_fused_moe}/`

---

### Task 1 (M0): Repo Skeleton, Decoupled Build, Reference Harness & Spike Archive

**Files:**
- Create: `LICENSE`, `.gitignore`, `CMakeLists.txt`, `scripts/fetch_cutlass.sh`
- Create: `csrc/include/hypergemm/types.h`, `csrc/include/hypergemm/hypergemm.h`, `csrc/runtime/device_props.cpp`, `csrc/kernels/legacy_qmma_ref.cu`, `csrc/bindings/torch_ops.cpp`
- Create: `python/hypergemm/__init__.py`, `python/hypergemm/ops.py`
- Create: `tests/ref.py`, `benchmarks/common.py`
- Copy (archive): `docs/experiments/{phase1,phase2,prespec}/` reports + essential raw CSVs/metadata (no `.venv`, no `.nsys-rep`, no binaries)

**Interfaces:**
- Produces `hypergemm::Status`, `hypergemm::DType { BF16, FP32 }`, `hypergemm::AScaleLayout { Auto, MK, KM }`, `hypergemm::BScaleLayout { NK, KN }`, `hypergemm::TilePolicy { Auto, Static128, Static64, Static32, Static16, RampRt, TwoBucket, HeteroL2 }`, `hypergemm::ReductionMode { Auto, Fp32Det, Fp32Atomic, Bf16Atomic }`, `hypergemm::W1Order { GateUp, UpGate }`, `hypergemm::DeviceProps get_device_props(int device)`.
- Produces `hypergemm::fp8_gemm_nt_legacy_ref(...)` (test-only deterministic `QMMA.16832.F32` reference).
- Produces `tests/ref.py`: `quant_fp8_1x128(x, eps=1e-12)`, `quant_fp8_128x128(w, eps=1e-12)`, `ref_fp8_gemm_fp64(a, b, a_scale, b_scale, a_layout, b_layout)`, `ref_fused_moe_fp32(...)`, `check_metrics(got, ref, rel_l2_max, cos_min)`.
- Produces `benchmarks/common.py`: `L2Flusher`, `bench_cold_hot`, `bench_cudagraph`, `nvml_snapshot`, `make_routing_counts`, `counts_to_topk_ids`.

- [ ] **Step 1:** Write `LICENSE` (Apache-2.0), `.gitignore`, `scripts/fetch_cutlass.sh` (pinned `39443ce4b67b`), and `CMakeLists.txt` with decoupled `libhypergemm.a` (`nvcc 13.1`, `-gencode arch=compute_120f,code=sm_120f`, `-lineinfo`, `-Xptxas=-v`, zero `libtorch` includes, links `cuda` driver API for `cuTensorMapEncodeTiled`) and `_C.so` (`g++` linked against `Torch`, no `nvcc` invocation). Options: `HYPERGEMM_CUTLASS_DIR`, `HYPERGEMM_CUDA_ARCHS="120f"`, `HYPERGEMM_ENABLE_ALL_SCHEDULERS=OFF`, `HYPERGEMM_BUILD_TESTS=ON`.
- [ ] **Step 2:** Implement `types.h`, `hypergemm.h`, `device_props.cpp` (with `make_tma_desc_2d`, `make_tma_desc_3d`, `check_alignment`, `grouped_gemm_workspace_bytes`, `moe_workspace_bytes`), minimal stub `torch_ops.cpp` + `python/hypergemm/{__init__.py,ops.py}` + `legacy_qmma_ref.cu` (warp-per-`16×8` tile using legacy `QMMA.16832.F32`, FP32 out).
- [ ] **Step 3:** Implement `tests/ref.py` and `benchmarks/common.py`. Archive Phase-1/Phase-2/pre-spec reports + essential CSVs/env logs into `docs/experiments/{phase1,phase2,prespec}/`. Install `pytest` into existing isolated `.venv` if absent.
- [ ] **Step 4:** Build with `cmake -G Ninja` pointing `HYPERGEMM_CUTLASS_DIR` to `spike_phase2/cutlass` and run `python -c "import hypergemm; print(hypergemm.device_info())"` + quick self-test of `legacy_qmma_ref` vs `ref_fp8_gemm_fp64`.
- [ ] **Step 5:** Commit `M0: repo skeleton, decoupled CUDA/Torch build, reference harness, and spike archive`.

---

### Task 2 (M1): Dense `fp8_gemm_nt` (`QMMA.SF(0x7F)`) & Gate `G1` Optimization

**Files:**
- Create: `csrc/kernels/ptx_sm120.cuh`, `csrc/kernels/swizzle_sm120.cuh`, `csrc/kernels/mainloop_fp8_sm120.cuh`, `csrc/kernels/dense_fp8_gemm.cu`
- Modify: `csrc/bindings/torch_ops.cpp`, `python/hypergemm/ops.py`, `CMakeLists.txt`
- Create: `tests/test_dense.py`, `benchmarks/bench_dense.py`, `benchmarks/profile_ncu.sh`
- Create: `docs/experiments/m1_dense/report.md` (+ raw CSV)

**Interfaces:**
- Consumes Task 1 `types.h`, `device_props.cpp`, `legacy_qmma_ref`.
- Produces `hypergemm::fp8_gemm_nt(const void* a, const void* b, const float* a_scale, int64_t as_sm, int64_t as_sk, const float* b_scale, BScaleLayout b_lay, void* out, DType out_dtype, int64_t M, int64_t N, int64_t K, cudaStream_t stream, int variant_override = -1)`.
- Produces Python `hypergemm.fp8_gemm_nt(a, b, a_scale, b_scale, *, a_scale_layout="auto", b_scale_layout="NK", out_dtype=torch.bfloat16, out=None)`.

- [ ] **Step 1:** Write `tests/test_dense.py` covering: (a) `0-ULP` bitwise equality of `fp8_gemm_nt(..., out_dtype=float32)` vs `legacy_qmma_ref` on `M∈{1,16,17,128,129,257}`, `N∈{128,256}`, `K∈{128,256,512}`; (b) `rel_l2 ≤ 1e-5, cos_sim ≥ 0.999999` (FP32) and `rel_l2 ≤ 3e-3, cos_sim ≥ 0.99999` (BF16) vs FP64 on normal/outlier/subnormal/near-max-448; (c) all 3 zero-copy `a_scale` layouts (MK, KM, strided `(1, M_pad)`) and both `b_scale` layouts (`NK`, `KN`), including **square ambiguity** `M=16, K=2048` and `N=K=512`; (d) `M=0`, `K%128!=0` error, `N%128!=0` error, non-contiguous error, OOB-guard canary on padded `out` slice; (e) NaN propagation.
- [ ] **Step 2:** Run `pytest tests/test_dense.py` and confirm FAIL (unimplemented).
- [ ] **Step 3:** Implement `ptx_sm120.cuh` (`QMMA.SF(0x7F)`, `ldmatrix.sync.aligned.m8n8.x4/x2`, `mbarrier` via CUTLASS, `warpgroup_reg_alloc/dealloc`, TMA 2D/3D load/store), `swizzle_sm120.cuh` (`B128/B64` offset + 1D M-group L2 swizzle parameterized by `sm_count, l2_bytes`), `mainloop_fp8_sm120.cuh` (warp-specialized `384` thr, `40r/232r`, pipelined `ldmatrix` + `QMMA.SF` + deferred-after-prefetch `K=128` FP32 promotion), and `dense_fp8_gemm.cu` with `V1` (`128×128×128`), `V2` (`128×128×64, s=4, store_m=64`), `V3` (`128×64×128`), `64×128×128`, and small-M `32×128×128` / `16×128×128` (plus `swap-AB` for `M≤16`). Wire into `torch_ops.cpp` & `ops.py`.
- [ ] **Step 4:** Build and verify `cuobjdump -sass` emits `QMMA.SF.16832.F32.E4M3.E4M3.E8`, check `-Xptxas=-v` (`0 B` mainloop spill), and verify `pytest tests/test_dense.py` PASS.
- [ ] **Step 5:** Implement & run `benchmarks/bench_dense.py` (cold/hot `128 MiB` flush) vs `CUTLASS 4.x 87b`, `FlashInfer cutlass`, and `DeepGEMM nv_dev` (`UE8M0`) on `sq_4096`, `sq_8192`, `M∈{1,16,64,256,1024,4096}` × LLM Linear shapes (`Qwen3`/`DeepSeek`). Iterate autonomously (ablate `V1/V2/V3`, stage count, L2 swizzle width, TMA cache hints, scale `cp.async`, `store_m=64`, register balance; run `ncu` if permitted or SASS/event diagnosis) toward `G1` (`8192³ ≥ 135 TF`, `4096³ ≥ 130 TF`, target `145–168 TF`), observing the 3-round `< 2%` stop-loss rule. Log all rounds to `docs/experiments/m1_dense/report.md`.
- [ ] **Step 6:** Dispatch independent code-review subagent on M1 diff, fix any defects, re-verify tests, and commit `M1: SM120 QMMA.SF(0x7F) dense FP8 block-scale GEMM`.

---

### Task 3 (M2): Ragged Contiguous & Masked Grouped GEMM (`G2`)

**Files:**
- Create: `csrc/kernels/grouped_fp8_gemm.cu`
- Modify: `csrc/kernels/mainloop_fp8_sm120.cuh`, `csrc/bindings/torch_ops.cpp`, `python/hypergemm/ops.py`, `CMakeLists.txt`
- Create: `tests/test_grouped.py`, `benchmarks/bench_grouped.py`, `docs/experiments/m2_grouped/report.md`

**Interfaces:**
- Consumes `mainloop_fp8_sm120.cuh`, `make_tma_desc_2d/3d` (single global descriptors, **zero tensormap updates**).
- Produces `hypergemm::fp8_grouped_gemm_nt_contiguous(...)` (with `m_offsets: int32[E+1]`, `workspace`, `TilePolicy`) and `hypergemm::fp8_grouped_gemm_nt_masked(...)` (with `masked_m: int32[E]`), plus `grouped_gemm_workspace_bytes`.
- Produces Python wrappers `hypergemm.fp8_grouped_gemm_nt_contiguous` and `hypergemm.fp8_grouped_gemm_nt_masked`.

- [ ] **Step 1:** Write `tests/test_grouped.py` covering: (a) ragged arbitrary `m_i` (`0, 1, 7, 16, 63, 64, 65, 127, 128, 129, 264, 721`), all-zero experts, `m_offsets[E] < M_cap`; (b) **cross-expert NaN isolation** (inject `0x7F` NaN into row 0 of expert `e+1` when expert `e` has `m_e = 17` and assert expert `e` output has 0 NaNs); (c) `0-ULP` vs per-expert `fp8_gemm_nt` (FP32 out) and FP64 tolerances across `MK`/`KM`/`(1, M_pad)` `a_scale` and `NK`/`KN` `b_scale`; (d) `masked` grouped GEMM (`masked_m=0`, `max_M` boundary); (e) **CUDA Graph capture/replay** with mutated `m_offsets` / `masked_m` contents (including switching active experts to all-zero and back).
- [ ] **Step 2:** Run `pytest tests/test_grouped.py` and confirm FAIL.
- [ ] **Step 3:** Implement `grouped_fp8_gemm.cu` reusing `mainloop_fp8_sm120.cuh` with single global 2D TMA (`A`) + 3D TMA (`B`), epilogue `row < row_end` store predication, device-side `m_offsets` / `masked_m` tile scheduling with per-group L2 swizzle, and static `BM ∈ {16, 32, 64, 128}` (`S0`). Wire bindings.
- [ ] **Step 4:** Build, check zero spill, confirm `pytest tests/test_grouped.py` PASS.
- [ ] **Step 5:** Benchmark 4 models (`Qwen3-30B`, `Qwen3-235B`, `DSV3-EP8`, `Mixtral-8x7B`) uniform & `zipf_1.0` vs `CUTLASS 87b`, `Triton`, `DeepGEMM nv_dev` (`UE8M0`); iterate toward `G2` (`Qwen3-30B T=8192 ≥ 115 TF`, `DSV3-EP8 ≥ 130 TF`, `Mixtral T=1024 gup ≥ 125 TF`, `masked ≤ 1.10× contiguous`). Record in `docs/experiments/m2_grouped/report.md`.
- [ ] **Step 6:** Independent code review subagent, fix issues, commit `M2: ragged contiguous and masked SM120 FP8 grouped GEMM`.

---

### Task 4 (M3): Routing-Aware Scheduler Ablation (`S0 / S1 / S2 / S3`, Gate `G3`)

**Files:**
- Create: `csrc/kernels/scheduler_sm120.cuh`, `csrc/kernels/plan_moe_tiles.cu`
- Modify: `csrc/kernels/grouped_fp8_gemm.cu`, `CMakeLists.txt`
- Create: `tests/test_scheduler.py`, `benchmarks/bench_scheduler.py`, `docs/experiments/m3_scheduler/report.md`

**Interfaces:**
- Produces `TaskDesc { int32_t expert_id, row_start, row_count, n_block; uint32_t mode; }` and GPU-side `plan_grouped_tiles_kernel` (heaviest-first by `m_i`, zero CPU sync, CUDA Graph safe, `< 10 µs` for `E ≤ 256`).
- Supports `S0` (static), `S1` (`ramp_rt`), `S2` (`two_bucket`), `S3` (`hetero_l2`: bulk `BM=128` `(4,2)` + co-scheduled `(e, n_tile)` tail `BM=64` `(2,4)` / `BM=32` / `BM=16`). Gated by `-DHYPERGEMM_ENABLE_ALL_SCHEDULERS=ON`.

- [ ] **Step 1:** Write `tests/test_scheduler.py` verifying identical outputs (`rel_l2 ≤ 1e-5` / `0-ULP` FP32 vs `S0`) for `S1`, `S2`, `S3` across uniform, `zipf_1.0`, `zipf_1.3`, `topk_only`, single-token expert, empty experts, `E=256`, and CUDA Graph replay with mutated `m_offsets`; plus `TORCH_CHECK` rejection when calling a disabled policy in default build.
- [ ] **Step 2:** Implement `plan_moe_tiles.cu` and `scheduler_sm120.cuh` (`S1` polymorphic single-config, `S2` two-bucket dual launch with early-exit on empty queue, `S3` `(e, n_tile)`-grouped heterogeneous tile with `(4,2)`/`(2,4)` warp remapping).
- [ ] **Step 3:** Build with `-DHYPERGEMM_ENABLE_ALL_SCHEDULERS=ON`, verify `pytest tests/test_scheduler.py` PASS.
- [ ] **Step 4:** Run `benchmarks/bench_scheduler.py` on skewed suite (`Qwen3-30B T=4096/8192`, `Qwen3-235B T=4096`, `DSV3-EP8 T=4096`, `Mixtral T=1024/2048` `zipf_1.0` + `Sage-A1.5` trace `e1-sage-a1.5.parquet` / `e3-bench.tsv`) and uniform suite, plus `nsys` plan-kernel overhead check (and `ncu` if available). Apply `G3` parsimony rule (`S3 ≥ +3%` over `max(S1,S2)`, `S2 ≥ +2%` over `S1`, `S1 ≥ +2%` over `S0`, uniform regression `≤ 3%`). Set `TilePolicy::Auto` default to the measured winner; document all results including negative ones in `docs/experiments/m3_scheduler/report.md`.
- [ ] **Step 5:** Independent code review, commit `M3: routing-aware scheduler ablation (S0-S3) and gate G3 decision`.

---

### Task 5 (M4): End-to-End Fused MoE (`fused_moe_fp8`, Gates `G4a–d`)

**Files:**
- Create: `csrc/kernels/fused_moe_fp8.cu` (`q0_route_and_plan`, `fc1_swiglu_quant`, `fc2_finalize`, deterministic FP32 reduce, FP32-scratch atomic reduce, BF16x2 atomic scatter-add)
- Modify: `csrc/bindings/torch_ops.cpp` (register `fused_moe_fp8` and `fused_moe_fp8_unfinalized` schemas), `python/hypergemm/ops.py`, `CMakeLists.txt`
- Create: `tests/test_fused_moe.py`, `benchmarks/bench_fused_moe.py`, `docs/experiments/m4_fused_moe/report.md`

**Interfaces:**
- Produces `hypergemm::fused_moe_fp8(...)` and Python `fused_moe_fp8(...)` matching Spec §5.1 #4 verbatim (`deterministic=True` default, `reduction_mode="auto"|"fp32_det"|"fp32_atomic"|"bf16_atomic"`, `w1_order="gate_up"|"up_gate"`, `do_finalize=True|False` returning `(fc2_out [M_cap, H] bf16 unweighted, token_map [M_cap] int32 s=t*k+j, m_offsets [E_local+1] int32)`).
- Carries forward **only** the M3 `G3`-winning dynamic scheduler (plus static policies); if `S3` won M3, re-gates `FC1-A` (`BM=64`) vs `FC2` (`BM=128`) separately.

- [ ] **Step 1:** Write `tests/test_fused_moe.py` covering: (a) BF16-in & pre-quantized FP8-in (all 3 `a1_scale` layouts); (b) `"gate_up"` vs `"up_gate"`, `"NK"` vs `"KN"`; (c) `deterministic=True` (`rel_l2 ≤ 5e-3, cos_sim ≥ 0.9999` vs same-quant FP32 ref, plus bitwise determinism across repeated runs), `fp32_atomic` (`rel_l2 ≤ 5e-3, cos_sim ≥ 0.9999`), `bf16_atomic` (`rel_l2 ≤ 1.2e-2, cos_sim ≥ 0.9995` vs FP32 ref AND `≤ 5e-3` vs BF16 sequential ref), plus `cos_sim ≥ 0.995` vs unquantized BF16 ref; (d) EP `local_expert_offset`, `-1` slots, **tokens with 0 local experts emitting exact `0.0` (even when `out` is pre-filled with `999.0`!)**, and `do_finalize=False` slot-index reconstruction test; (e) `apply_router_weight_on_input=True` (`top_k=1` pass, `top_k>1` `TORCH_CHECK` error); (f) CUDA Graph capture/replay with mutated `topk_ids`/`topk_weights`; (g) real `Qwen3-30B-A3B-FP8` weight slice check (fetch 1 small safetensors layer slice via HTTP range if reachable, else mark skipped only when offline).
- [ ] **Step 2:** Implement `fused_moe_fp8.cu`:
  - `q0_route_and_plan`: `1×128` dynamic quant (reciprocal `448.0f / denom`, `eps=1e-12`), fused `output.zero_()` when needed, route histogram/prefix/assign (`s = t*top_k+k`), device-side plan.
  - `fc1_swiglu_quant`: `FC1-A` (`BM=64, BN_out=128, BK=64, s=4`, `M`-first L2 swizzle) + single-pass register warp-reduce `1×128` FP8 quant (`512 B` SMEM, 1 barrier, single-lane `sf1` write), TMA `gather4` (`t = s / top_k`) vs explicit scatter ablation, plus `FC1-B` (`BM=128, BN_out=64` 2-subtile) if `FC1-A` is L2-limited.
  - `fc2_finalize`: contiguous `q1` read, `BM∈{16,32,64,128}` + L2 swizzle; 3 finalization paths (`fp32_det` default, `fp32_atomic`, `bf16_atomic` via `RED.ADD.NOFTZ.BF16x2`) + `do_finalize=False`.
- [ ] **Step 3:** Build, verify `0 B` mainloop spill, verify `pytest tests/test_fused_moe.py` PASS (never relaxing any tolerance!).
- [ ] **Step 4:** Run `benchmarks/bench_fused_moe.py` (cold/hot, eager + CUDA Graph for `T=1,4,16`) across all 4 models vs `sm12x_dsfp8`, `triton_fp8_bw`, `cudnn_frost_mxfp8` (UE8M0 ref), `DeepGEMM nv_dev` (GEMM-only ref), comparing `fp32_det` vs `fp32_atomic` vs `bf16_atomic`. Run `nsys` to confirm zero `cudaStreamSynchronize`/`cudaMemcpyDtoH`. Iterate autonomously toward `G4a–d` (`Qwen3-30B T=8192 ≥ 110 TF`, `Qwen3-235B/DSV3 ≥ 120 TF`, `Mixtral ≥ 125 TF`, memory-bound `T≥4 ≤ 1.10×`, `T=1 ≤ 1.15×`). Write `docs/experiments/m4_fused_moe/report.md`.
- [ ] **Step 5:** Independent code review subagent, fix issues, commit `M4: end-to-end SM120 fused FP8 MoE with strict FP32 and opt-in BF16 atomic reduction`.

---

### Task 6 (M5 Local): Packaging, `vLLM` / `FlashInfer` Adapters & Technical Review Docs

**Files:**
- Create: `pyproject.toml`, `setup.py` (or `scikit-build-core`), `python/hypergemm/adapters/vllm.py`, `python/hypergemm/adapters/flashinfer.py`, `patches/vllm_register.diff`
- Create: `tests/test_adapters.py`, `README.md`, `docs/architecture.md`, `docs/experiments/summary.md`, `benchmarks/e2e_vllm_qwen3.sh` (ready for cloud rental)

**Interfaces:**
- `HyperGemmFp8MoERunner` (matches `FlashInfer 0.7.8` `MoERunner` lifecycle, tested against **real** installed `flashinfer 0.7.8`).
- `HyperGemmFusedMoEExperts` (matches `vLLM@8d681637ea60` `FusedMoEExpertsModular` for `[T, H]` TP / AllGather EP + optional non-contiguous `expert_map[topk_ids]` remap; tested against contract mock locally, ready for real `vLLM` on rented GPU — or real `vLLM` locally if a compatible prebuilt wheel is available).

- [ ] **Step 1:** Implement `adapters/flashinfer.py`, `adapters/vllm.py`, `patches/vllm_register.diff`, and `tests/test_adapters.py` (incl. `expert_map` remap & `torch.compile` meta-kernel smoke test).
- [ ] **Step 2:** Verify `pytest tests/test_adapters.py` PASS and build/install wheel locally (`pip install --no-build-isolation -e .` or `python -m build --no-isolation`).
- [ ] **Step 3:** Write `README.md`, `docs/architecture.md` (deep technical walkthrough for user review: SM120 microarch, `QMMA.SF(0x7F)`, register/SMEM math, L2 swizzle, `S0–S3` ablation, FC1 epilogue, failure log), `docs/experiments/summary.md` (all final verified tables strictly separating measured vs cloud-pending), and `benchmarks/e2e_vllm_qwen3.sh` (cloud verification script for RTX PRO 6000 96 GB / `2× 5090`).
- [ ] **Step 4:** Full test suite (`pytest -v`), `git status` cleanliness check (no untracked build/cache junk), final whole-repo independent code review subagent, commit `M5: packaging, vLLM/FlashInfer adapters, and technical review docs`.
