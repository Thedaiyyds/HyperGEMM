# M3 Experiment Report: Routing-Aware Scheduler Ablation (`S0–S3`) & Gate `G3`

- **GPU**: NVIDIA GeForce RTX 5060 Ti (SM120, `36 SMs`, `32 MiB` L2, `180 W` board TDP, exact FP8 `QMMA.SF` ridge point `~160 TF / 426 GB/s = 375 FLOP/B`).
- **Methodology**: Steady-state TDP warmup (`250 × 4096³` BF16 GEMMs before timing), **3 interleaved rounds** (forward on even rounds, reversed on odd rounds to cancel thermal/TDP clock drift), cold L2 (`128 MiB` flush), median across rounds, per-row NVML snapshots, deterministic random permutation of synthetic `zipf` expert indices (so hot experts are never artificially placed at index 0), plus real Apache-2.0 `InternScience/Sage-A1.5` (`E=256, k=8`, 40-layer `code` task) routing traces (`sage_all` all-layer histogram folded to 128; `sage_l38` median-skew layer 38; `sage_ep8_l38` exact EP8 rank-0 slice `0..31`).
  - **Repeatability check**: across all 3 rounds, identical-kernel `auto` vs `static_128` geomean is **`1.0002×–1.0004×`** (`min = 0.9983×`, `max = 1.0031×`), confirming `±0.3%` noise floor with zero TDP drift.
- **Spills & Correctness**: All M3 kernels (`plan_grouped_tiles_kernel`, `grouped_sorted_static_kernel`, `grouped_hetero_l2_kernel`) compiled with **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**. All `27 / 27` M3 tests pass (`tests/test_scheduler.py`: empirical `0-ULP` FP32 vs `static_128` across `uniform`, `zipf_1.0`, `zipf_1.3`, `topk_only`, unsorted ragged mix, single-token experts, `E=256`, all-zero experts, cross-expert NaN isolation, and CUDA Graph replay with mutated `m_offsets`).
- **Planner Overhead (`nsys`, `E=256`, `255` active experts)**: `plan_grouped_tiles_kernel` median **`11.65 µs`** (`0.8%` of `1405 µs` GEMM; guarded early-exit `Cfg128` kernel **`0.96 µs`**; `0` `cudaMemcpyDtoH`, `0` mid-launch `cudaStreamSynchronize`). On all-zero `E=256` hot proxy, `hetero_l2` plan+launch takes **`9.57–10.90 µs`** vs `static_128` **`22.08 µs`** (36 SMs scanning 256 offsets).

## 1. Optimization Rounds & Isolated Findings (3-Round Progression)

Raw CSVs: [bench_scheduler_r1.csv](bench_scheduler_r1.csv), [bench_scheduler_r2.csv](bench_scheduler_r2.csv), [bench_scheduler_r3.csv](bench_scheduler_r3.csv).

| Round | Design Change | `S1 ramp_rt` skew gm (`n=15`) | `S2 two_bucket` skew gm | `S3 hetero_l2` skew gm (`min..max`) | `S3` unif gm (`min`) |
|---|---|---:|---:|---:|---:|
| **R1** | Heaviest-first LPT (`desc`) bitonic sort, fine `choose_group_m` (`{1,2,3,4,5,6,8,10,12,16}` + single-pass penalty when `B > 0.75·L2`), `S3` dynamic `atomicAdd` (`chunk=1`) + 4-slot SMEM task ring | `0.9842×` | `0.9914×` | `1.0008×` (`0.9605..1.0701×`) | `0.9796×` (`0.9132×`) |
| **R2** | Regime-aware `alt_hc` ordering (`[hot_0, cold_0, ...]`) when `num_n_tiles < sm_count`; `S3` switched to lockstep `blockIdx.x += gridDim.x` (no atomic) | `0.9996×` | `0.9912×` | `0.9708×` (`0.9111..1.0608×`) | `0.9833×` (`0.9749×`) |
| **R3** | Keep `alt_hc` (`num_n_tiles < sm_count`) + `desc` (`≥ sm_count`); `S3` restores dynamic `atomicAdd` with `chunk=2` for `K ≤ 1024` + guarded pure-128 fast path (`has_hetero == 0`); raise `S1` `BM=64` cost weight `0.556 → 0.620` | **`1.0054×`** | `0.9909×` | **`1.0169×`** (`0.9882..1.0602×`) | **`0.9935×`** (`0.9874×`) |

### Three Key Empirical Discoveries

1. **Regime-aware expert ordering beats textbook LPT (`desc`) on fine-grained MoE** (isolated via `static_128` ordering micro-ablation, no scheduler change):

   | Workload (`zipf_1.0`) | `desc` (LPT) | `rand` | `alt_hc` (`[hot, cold]`) | `asc` | Why |
   |---|---:|---:|---:|---:|---|
   | `qwen3_30b T=4096` (`num_n_tiles = 12/16 < 36`) | `2911.2 µs` | `2841.6 µs` | **`2849.8 µs`** (`-2.1%`) | `3023.9 µs` | `desc` segregates compute-bound hot and DRAM-bound cold experts into serial phases; interleaving overlaps DRAM fetches with MMA across concurrent SMs |
   | `qwen3_235b T=4096` (`num_n_tiles = 24/32 < 36`) | `11202.1 µs` | `10894.4 µs` | **`10779.7 µs`** (`-3.8%`) | `11351.6 µs` | Same: `alt_hc` saves `422 µs` vs `desc` and `115 µs` vs `rand` |
   | `mixtral T=1024` (`num_n_tiles = 224/32 ≥ 36`) | **`5656.6 µs`** | `5816.9 µs` | `5775.4 µs` | `5871.7 µs` | One expert spans `> 6` full 36-SM waves; hot/cold never coexist, so classic LPT `desc` minimizes tail wave (`-2.8%` vs `rand`, `-4.1%` vs `asc`) |

   This also explains why `S2` (`two_bucket`) consistently loses (`0.9909×`): splitting hot (`BM=128`) and cold (`BM=64/32`) into separate kernel launches inserts a hard barrier between compute-bound and DRAM-bound phases.

2. **Heterogeneous tiling requires dynamic work-stealing on SM120**: In R2, switching `S3` from `atomicAdd` to static `blockIdx.x += 36` caused `mixtral T=1024 zipf_1.0` to drop from `1.0701×` to `0.9690×` (`-9.5%`) and `qwen3_235b zipf_1.0` from `0.9750×` to `0.9111×` (`-6.5%`). When `group_m ∈ {3, 4, 6, 12}` divides `sm_count = 36`, a fixed subset of SMs (`sm_id % group_m == group_m - 1`) receives **all** fast `BM=64/32` tail tiles while the remaining SMs receive **only** `BM=128` tiles, creating severe static load imbalance. Conversely, pure `chunk=1` `atomicAdd` without a uniform guard hurt short-`K` uniform `qwen3_30b T=8192` (`g2`, `K=768`, `k_tiles=6`) by `-8.7%` in R1; R3's pure-128 fast-path guard + `chunk=2` (`K ≤ 1024`) eliminates that regression (`-1.26%` worst uniform across all 7 rows).

3. **Why Hypothesis #2's `+10–22%` gain was overstated (DRAM ridge-point ceiling)**: M2 already eliminated M-padding overhead. Under `zipf_1.0` on `Qwen3-30B/235B`, most cold experts have `m_i ∈ [35, 100]` (`AI = 70–200 FLOP/B`), far below RTX 5060 Ti's exact-FP8 ridge point (`375 FLOP/B`). Shrinking `BM=128 → 64/32` saves 44–59% of MMA cycles, but those cycles are hidden behind the **unchanged** DRAM weight fetch (`B` must still be loaded once per active expert). On compute-heavier `g1` (`K = H ≥ 2048`) and large-expert models (`Mixtral`, `DSV3`, real `Sage-A1.5`), `S3` delivers real, consistent wins.

## 2. Final R3 Summary vs `S0` (`auto`)

| Suite (`n`) | `S0 auto` | `static_128` | `static_64` | `S1 ramp_rt` | `S2 two_bucket` | `S3 hetero_l2` (`min..max`) |
|---|---:|---:|---:|---:|---:|---:|
| **Spec `G3` skewed** (`zipf_1.0` + `Sage-A1.5`, `n=11`, `g1+g2`) | `1.0000×` | `1.0004×` | `0.9572×` | `1.0090×` | `0.9927×` | **`1.0234×`** (`0.9922..1.0602×`) |
| **All skewed** (incl. `zipf_1.3`, `topk_only`, `n=15`, `g1+g2`) | `1.0000×` | `1.0003×` | `0.9574×` | `1.0054×` | `0.9909×` | **`1.0169×`** (`0.9882..1.0602×`) |
| **Spec `G3` `g1`-only** (`K=H ≥ 2048`, `n=11`) | `1.0000×` | `1.0005×` | `0.9613×` | `1.0119×` | `0.9939×` | **`1.0375×`** (`1.0115..1.0642×`) |
| **Coarse / Large-E** (`Mixtral` + `DSV3`, `n=5`, `g1+g2`) | `1.0000×` | `0.9999×` | `0.9361×` | `1.0166×` | `1.0106×` | **`1.0345×`** (`1.0180..1.0602×`) |
| **Uniform guard** (`n=7`, `g1+g2`) | `1.0000×` | `1.0004×` | `0.9329×` | `0.9935×` | `0.9949×` | `0.9935×` (`0.9874..0.9983×`) |
| **Memory-bound sanity** (`Qwen3-30B T=256/1024 zipf_1.0`, `n=2`) | `1.0000×` | `0.9968×` | `1.0058×` | `0.9880×` | `0.9850×` | `0.9960×` (`0.9927..0.9994×`) |

Selected real-trace & Mixtral highlights (`S3 hetero_l2` vs `S0 auto`, R3, `g1+g2`):
- `mixtral_8x7b T=1024 zipf_1.0`: `5885.5 → 5551.4 µs` (**`1.0602×`**, `130.0 TF`; R1 hit `5481.5 µs` / `1.0701×`)
- `mixtral_8x7b T=2048 zipf_1.0`: `10288.7 → 9885.9 µs` (**`1.0407×`**, `146.0 TF`; R1 hit `9764.4 µs` / `1.0518×`)
- `qwen3_30b T=4096 sage_l38`: `2807.9 → 2700.5 µs` (**`1.0397×`**, `114.5 TF`)
- `qwen3_235b T=4096 sage_l38`: `10600.5 → 10233.9 µs` (**`1.0358×`**, `120.9 TF`)
- `qwen3_30b T=4096 sage_all`: `2722.4 → 2635.8 µs` (**`1.0328×`**, `117.3 TF`)
- `dsv3_ep8 T=4096 sage_ep8_l38`: `5361.7 → 5223.2 µs` (**`1.0265×`**, `138.1 TF`)

## 3. Gate `G3` Parsimony Decision (Strict, No Goalpost Moving)

Per Spec §3.3, on the pre-registered `G3` skewed suite (`g1+g2` geomean, uniform regression `≤ 3%` / geomean `≤ 1.01×`):
- `S1` vs `S0`: `+0.90%` (`< +2.0%` required) → **rejected as default**.
- `S2` vs `S1`: `-1.61%` (`< +2.0%` required) → **rejected as default**.
- `S3` vs `S0`: **`+2.34%`** (`+1.43%` vs `max(S1, S2)`, uniform guard passed at `-0.65%` geomean / `-1.26%` worst). Although `S3` is strictly the strongest scheduler on `10/11` rows (and `11/11` on `g1` at `+3.75%`), its `+1.43%` margin over `S1` (and `+2.34%` over `S0`) is **below the pre-registered `≥ +3.0%` parsimony bar**.

**Decision**: Keep **`TilePolicy::Auto` mapped to `S0` (static `BM` selection)** in the default lean release build (`-DHYPERGEMM_ENABLE_ALL_SCHEDULERS=OFF`) and in M4 `fused_moe_fp8` (minimizing AOT kernel count and eliminating planner overhead on latency-critical decode). Retain `S1/S2/S3` cleanly behind `-DHYPERGEMM_ENABLE_ALL_SCHEDULERS=ON` for full ablation reproducibility and opt-in use on large-`E`/large-`K` skewed prefill workloads.
