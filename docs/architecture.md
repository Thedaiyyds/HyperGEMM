# HyperGEMM Architecture & Engineering Retrospective

This document explains the SM120 microarchitectural design, kernel implementation, optimization iterations, and negative results across M0–M5 so the codebase can be reviewed end-to-end.

---

## 1. Two-Target Decoupled Build & Contracts

- **`libhypergemm.a`** (`csrc/runtime/`, `csrc/kernels/`): Pure C++17 + CUDA (`nvcc -gencode=arch=compute_120f,code=sm_120f -lineinfo -Xptxas=-v`, `--use_fast_math` **OFF**), **zero `libtorch` dependency** (verified via `nm`), no hidden allocations (callers pass explicit `workspace` sized by `grouped_gemm_workspace_bytes` / `moe_workspace_bytes`).
- **`_C.so`** (`csrc/bindings/torch_ops.cpp`): Thin C++20 `TORCH_LIBRARY(hypergemm)` module compiled by host `g++` (bypassing `nvcc` / PyTorch `2.15` CUDA minor-version & C++20 friction), propagating `_GLIBCXX_USE_CXX11_ABI` `PUBLIC` to `hypergemm`.
- **Schema & aliasing safety**: Functional ops (`op(...) -> Tensor`) and mutating ops (`op_out(..., Tensor(a!) out) -> Tensor(a!)`) are split cleanly; `workspace` is annotated `Tensor(b!)?`. Python wrappers in [`python/hypergemm/ops.py`](../python/hypergemm/ops.py) unify them behind an optional `out=` keyword and register `FakeTensor` meta kernels. When `workspace=None`, PyTorch's `at::empty` (`CUDACachingAllocator`) supplies a CUDA Graph–private-pool-safe buffer.
- **Validation**: Every binding validates CUDA device equality, `CUDAGuard`, alignment, and `tensors_overlap` alias rejection *before* empty-tensor early exits (`M==0`, `E==0`, `T==0`).

---

## 2. SM120 Microarchitecture & `QMMA.SF(0x7F)`

On RTX 5060 Ti (SM120):
- **36 SMs**, **32 MiB L2**, **101,376 B (99 KiB)** opt-in dynamic SMEM per SM (all kernels `static_assert(kSmemBytes <= 100352)` to reserve 1 KiB for `__align__(1024)` / driver overhead), **65,536** 32-bit registers per SM, **180 W** board TDP, **`426.1 GB/s`** empirical DRAM bandwidth.
- **Exact-FP8 ridge point**: `~160 TF / 426.1 GB/s ≈ 375 FLOP/B` (`205.0 TF` microbenchmark ceiling vs `105.1 TF` for legacy `QMMA.16832.F32`).

### Unity-Scale `QMMA.SF` (`csrc/kernels/ptx_sm120.cuh`)
Legacy `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` runs at half rate on SM120. Instead, HyperGEMM emits:
```ptx
mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X
  .m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
  {d0..d3}, {a0..a3}, {b0, b1}, {c0..c3}, {0x7f7f7f7f}, {0, 0}, {0x7f7f7f7f}, {0, 0};
```
*(Prior art: `vllm-project/humming`, `mxmma.cuh:36` `kSFOne = 0x7f`.)*

Because `0x7F` in `UE8M0` is strictly `2^0 = 1.0`, every `K=32` MMA atom accumulates an unscaled FP32 dot product into `tmp`. Once per `K=128` block (4 `K=32` steps), exact FP32 block scales promote `tmp` into `fin`:
```cpp
fin[m][n][i] = fmaf(tmp[m][n][i], sa * sb, fin[m][n][i]);
```
- **Bitwise audit**: On RTX 5060 Ti, verified `0-ULP` bitwise equality (`19/19` extended suites, `172,032` outputs, plus full M1/M2 unit tests) against `legacy_qmma_ref` (`QMMA.16832.F32`). This is an **empirical** SM120 guarantee, not a PTX guarantee on untested silicon (e.g., SM121).
- **Zero-copy scale layouts**: `a_scale` is accepted in `MK`, `KM`, or strided `(1, M_pad)` without transposition (`resolve_a_scale_2d` also handles degenerate `M <= 1` / `kb <= 1` `KM` cases); `b_scale` is accepted in `NK` or `KN`.

---

## 3. Warp-Specialized Mainloop (`csrc/kernels/mainloop_fp8_sm120.cuh`)

- **CTA layout**: `384` threads (`12` warps, `__launch_bounds__(384, 1)`):
  - **Producer warpgroup** (`warps 8..11`, `128` threads): `setmaxnreg.dec.sync.aligned.u32 40` (`USETMAXREG.DEALLOC.CTAPOOL 0x28`).
  - **Math warpgroups** (`warps 0..7`, `256` threads): `setmaxnreg.inc.sync.aligned.u32 232` (`USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xe8`).
  - Total register budget: `128 × 40 + 256 × 232 = 64,512 ≤ 65,536`.
- **SMEM & pipelining (Dense/Grouped `128×128×128 s=3`)**: `3 × (16 + 16) KiB = 96 KiB` + 6 `mbarrier`s (`48 B`, aligned) = `98,432 B ≤ 100,352 B`.
- **Key M1 optimizations**:
  1. **Cross-stage `prefetch_stage_k0`**: Wait on `full_bar[next]` and issue `ldmatrix.x4(ks=0)` *before* the `K=128` FP32 `fmaf` promotion so scale FFMAs hide `mbarrier`/`ldmatrix` latency.
  2. **XOR offset folding**: Precompute swizzled base offsets for `ks=0` only (`6` regs instead of `24`), then compute `base ^ (ks << 5)` since `ks * 32` is XOR-invariant with the TMA `SWIZZLE_128B`/`SWIZZLE_64B` row bits.
  3. **`kb+1` scale prefetch**: Issue `__ldg` for `kb+1` scales before executing the `64` `QMMA.SF` ops of `kb`, hiding the `16 KiB` `KM` stride latency (`+9.4–9.6 TF` on `KM`).
  4. **Async-proxy fence**: Before `lane == 0` signals `mbarrier_arrive(&empty_bar[st])`, every math warp executes `fence.proxy.async.shared::cta` + `__syncwarp()` to order generic-proxy `ldmatrix` reads ahead of the producer's async TMA/copy overwrite (`0%` measured throughput penalty: `165.3 TF` at `4096³`, `162.5 TF` at `8192³`).

---

## 4. Zero-Tensormap-Update Grouped GEMM (M2)

- **Contiguous**: One global 2D TMA descriptor `(K, M_cap)` for `A` and one 3D descriptor `(K, N, E)` for `B`. Because `K % 128 == 0`, every expert start row `m_offsets[e]` is 128-byte aligned without padding.
- **Masked**: One global 3D TMA descriptor `(K, max_M, E)` for `A` and `(K, N, E)` for `B`.
- **Boundary & NaN isolation**: `m_offsets` is clamped to `[0, M_cap]` and `masked_m` to `[0, max_M]`. Rows beyond `row_end` may be loaded into the tail of a `BM` tile (or zero-filled by TMA past `M_cap`), but GEMM M-rows are strictly independent, `a_scale` pointers clamp to `last_r`, and the epilogue predicates every store on `row < row_end`. Injecting `0x7F` NaN into expert `e+1` row 0 produces `0` NaNs in expert `e`.
- **L2 swizzle**: `swz::choose_group_m` picks `group_m` dynamically from runtime `sm_count` and `l2_bytes` so concurrent `B` tiles stay within `75%` of L2 while minimizing perimeter traffic, computed lazily only when a CTA enters a new expert.

---

## 5. Routing-Aware Scheduler Ablation (M3)

Full data in [`docs/experiments/m3_scheduler/report.md`](experiments/m3_scheduler/report.md). Evaluated `S0` (static `BM`), `S1` (RaMP-style single-config selection), `S2` (two-bucket `bulk`/`small`), and `S3` (single-kernel `(expert, n_tile)` L2-co-scheduled heterogeneous `BM=128/64/32`) with a compact `32 B` `SortedExpert` bitonic planner (`11.65 µs` median at `E=256`, `0` `cudaMemcpyDtoH`).

### Three Empirical Discoveries
1. **Regime-aware expert ordering (`alt_hc` vs LPT `desc`)**: When `num_n_tiles < sm_count` (`Qwen3-30B/235B`), textbook LPT (`desc`) segregates compute-bound hot and DRAM-bound cold experts into serial phases. Alternating `[hot_0, cold_0, ...]` (`alt_hc`) overlaps DRAM fetches with MMA across concurrent SMs, saving `2.1%–3.8%` (`11202 → 10780 µs` on `Qwen3-235B`). When `num_n_tiles ≥ sm_count` (`Mixtral`), one expert fills `> 6` waves so hot/cold never coexist, and classic `desc` wins (`-2.8%` vs `rand`). This also explains why `S2` (`two_bucket`) regresses (`0.9909×`, `n=15` all-skewed; `0.9927×` on `n=11` Spec G3): two separate launches serialize hot and cold phases.
2. **Heterogeneous tiling requires dynamic work-stealing**: Static `blockIdx.x += 36` caused up to `-9.5%` regression (`Mixtral T=1024`) whenever `group_m ∈ {3, 4, 6, 12}` divided `sm_count = 36`, routing all fast tail tiles to the same subset of SMs. Restoring `atomicAdd` work-stealing (`chunk=2` for `K ≤ 1024`) + a pure-128 fast-path guard eliminated both aliasing and uniform regressions.
3. **Gate `G3` parsimony ruling (DRAM ridge-point ceiling)**: Under `zipf_1.0` on `Qwen3-30B/235B`, cold experts (`m_i ∈ [35, 100]`, `AI = 70–200 FLOP/B`) lie far below SM120's `375 FLOP/B` ridge point, so shrinking `BM` saves MMA cycles hidden behind unchanged DRAM weight reads. `S3` achieved **`1.0234×`** geomean on the pre-registered Spec `G3` skewed `g1+g2` suite (`+1.43%` over `S1 = 1.0090×`; `1.0375×` on `g1`-only; up to `1.0602×` on `Mixtral` and `1.0397×` on real `Sage-A1.5`). Because `+1.43%` was below the pre-registered `≥ +3%` parsimony bar, **`TilePolicy::Auto` stays `S0`** in the default release build (`-DHYPERGEMM_ENABLE_ALL_SCHEDULERS=OFF`), while `S1–S3` remain reproducible behind `-DHYPERGEMM_ENABLE_ALL_SCHEDULERS=ON`.

---

## 6. End-to-End Fused MoE (M4, `csrc/kernels/fused_moe_fp8.cu`)

### Stage 0: Quantization & Routing
- For `M_cap ≤ 1024 && E_local ≤ 1024` with BF16 input, `quant_and_route_small_kernel` fuses both into **1 launch** (`blockIdx.x == 0` runs single-CTA `route_small`, `blockIdx.x ≥ 1` runs `quant_1x128_bf16` in parallel; `2.94 µs` at `T=1`), dropping `Qwen3-30B T=1 CG` from `133.1 → 127.0 µs`.
- Larger batches run `quant_1x128_bf16_kernel` (`116.7 µs` at `T=8192`) followed by 4 tiny all-GPU routing kernels (`42.0 µs` total, `0` CPU sync).

### Stage 1: Fused Dual-GEMM `FC1` + SwiGLU + `1×128` FP8 Quant
- **Why not `128×128` dual-acc in one shot?** Holding `fin_g, fin_u, tmp_g, tmp_u` for `128 × 256` across `256` math threads takes `256 > 232` registers/thread.
- **Two complementary zero-spill tiles**:
  - **`FC1-A` (`64×128×64 s=4`)**: Dual accumulators `128r`, `sA(4K)+sBg(8K)+sBu(8K) × 4 = 80 KiB` + bars/ping-pong `s_amax`/`s_tok` (`83,328 B = 81.4 KiB`). Loads `a1_q` **once** per `128`-col output block.
  - **`FC1-B` (`128×64×128 s=3`)**: Processes two sequential 64-col halves inside the same CTA (`h0_saved` held in `32` regs, combined in a single `s_amax[128][2]` = `1 KiB` buffer). SMEM = `48K + 24K + 24K + 128B + 1K + 512B = 99,968 B ≤ 100,352 B`. Matches M1/M2's `128×128×128 s=3` geometry and halves `W1` reads vs `BM=64`.
  - **L2-aware dispatch**: Under `TilePolicy::Auto`, `FC1-B` runs when `bm >= 128 && T * H <= 0.75 * l2_bytes`; otherwise `FC1-A` avoids reloading an oversized `a1_q` twice per 128-col block (fixing `DSV3-EP8 T=4096 unif` `6109.7 → 5638.7 µs`). Explicit `static_128` still honors `FC1-B`.
- **Cooperative 128-thread `cp.async.cg` vs `TMA gather4`**: In R1, warp 8 lane 0 serialized `16` (`FC1-A`) or `32` (`FC1-B`) `UTMALDG.2D.GATHER4` instructions per K-stage while the other 127 producer threads sat idle. Replacing `gather4` with all `128` producer threads issuing coalesced `16 B` `cp.async.cg.shared.global.L2::128B` directly into swizzled `smem_a`—synchronized with warp 8 leader's 2 `3D TMA` loads (`Bg`, `Bu`) on the **same** `mbarrier` via `mbarrier_init(1 + 128)`, `mbarrier.arrive.expect_tx(2 * kStageBBytes)`, and `cp.async.mbarrier.arrive.noinc.shared::cta.b64`—accelerated `Qwen3-30B` by **`+11.9%–14.5%`** and prevented `FC1-B gather4`'s `8600.6 µs` collapse on `DSV3-EP8 T=4096`.
- **Single-pass register-reduce epilogue & coalesced `q1` store**: Computes exact `expf` / IEEE-754 `silu(g) * u` in registers, reduces `amax` across 4 lanes (`__shfl_xor_sync`) and across `N_WARPS` via `s_amax` + `named_barrier_sync(1, 256)`, then repacks `uint16_t` `fp8x2` across 4 lanes via `__shfl_sync` into coalesced `STG.64` (`32 B` = 1 L2 sector) or `STG.128` (`64 B`), eliminating `4×` sector write amplification with zero extra SMEM.

### Stage 2: `FC2` + Three Reduction Modes
- **`fp32_det` (v1 default, `deterministic=True`)**: `FC2` writes contiguous `BF16` rows (`1527.7 µs`), followed by `uint4`-vectorized `det_reduce_fp32_kernel` (`708.2 µs`, `~426 GB/s` = `~100%` empirical DRAM BW; `2.18 µs` at `T=1`). Bit-exact across runs.
- **`bf16_atomic` (explicit opt-in)**: Fused `RED.ADD.NOFTZ.BF16x2` (`2146.8 µs` + `cudaMemsetAsync`). Within `~0–3%` of `fp32_det`; kept opt-in pending full-model cloud quality checks.
- **`fp32_atomic`**: Scattered scalar `atomicAdd` into a `[T, H]` FP32 scratch buffer (`67.1 MB > 32 MiB L2` at `Qwen3-30B T=8192`) + `BF16` cast (`4147.7 + 199.0 µs` + memset) — **`1.94×` slower** than `fp32_det`.

---

## 7. Notable Bugs Caught & Negative-Result Log

1. **PyTorch CUDA scalar-division 1-ULP discrepancy**: `quant_1x128_bf16_kernel` had `0` diffs against FP64→FP32 and CUDA tensor-tensor `div.rn.f32`, while PyTorch's scalar `denom / 448.0` and `448.0 / denom` differed by 1 ULP on `40/128` scales (e.g., `1.53125 / 448.0 = 0x3b600000` exact vs `0x3b600001`). Fixed `tests/ref.py:quant_fp8_1x128` to use tensor-tensor `torch.tensor(448.0)` rather than relaxing tolerances.
2. **`cp.async.mbarrier.arrive` vs `.noinc`**: Omitting `.noinc` increments the expected/pending arrival count before decrementing on completion (net `0` arrivals), deadlocking against `mbarrier_init(1 + 128)`. Adding `.noinc` immediately resolved the hang.
3. **Producer spill under `setmaxnreg.dec 40`**: `cuobjdump -sass` showed `56–104 B` spills occurred strictly inside the `USETMAXREG.DEALLOC 0x28` producer region (due to `row_t[8]` + 64-bit pointer arithmetic), not the `232`-reg math region. Caching `s_tok[BM]` in SMEM (`named_barrier_sync(2, 128)`) and storing `int32_t tok0/tok1` across `FC1-B`'s `half` loop returned all GEMM/MoE kernels to **`0 B` stack frame / `0 B` spill** (`plan_grouped_tiles_kernel` has a `128 B` non-spill stack frame with `0 B` spill stores/loads).
4. **Unscaled synthetic weights skew `expf` timing**: In `nsys`, `w1 = randint(0, 100)` with `w1s = 1` pushed `fin_g` strongly positive/negative and slowed `fc1_b` from `3189.7 µs` (realistic Gaussian) to `3489.3 µs` due to IEEE `expf` overflow/subnormal paths. All reported benchmarks use realistic quantized Gaussian weights.
5. **M4 R2 (`FC1-A BK=128 s=2`) rejected**: `STAGES=2` starved the pipeline on larger `K` (`Qwen3-235B -1.4%`, `Mixtral -2.2%`).
6. **M3 `S3` rejected from default build**: `+1.43%` over `S1` (`+2.34%` over `S0`) fell below the pre-registered `≥ +3%` gate `G3` bar; kept behind `-DHYPERGEMM_ENABLE_ALL_SCHEDULERS=ON`.
