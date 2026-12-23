# M4: End-to-End Fused Block-FP8 MoE (`fused_moe_fp8`) — Report & Ablation

**Hardware**: NVIDIA GeForce RTX 5060 Ti (Blackwell SM120, 36 SMs, 32 MiB L2, 101,376 B opt-in SMEM/SM, empirical DRAM BW `426.1 GB/s`, `180 W` TDP).  
**Toolchain**: CUDA 13.1 (`-gencode=arch=compute_120f,code=sm_120f -lineinfo -Xptxas=-v`, `--use_fast_math` **OFF**), PyTorch `2.15.0+cu132`, `-DHYPERGEMM_ENABLE_ALL_SCHEDULERS=OFF` (default release build).  
**Contract**: Exact FP32-scale DeepSeek-style Block FP8 (`E4M3FN`, `1×128` activation, `128×128` weight), `BF16`-in → `BF16`-out (unless noted), **Cold L2 `128 MiB` flush**, median (`p50`) ± IQR. Steady-state TDP warmup (`150×` `4096³` BF16 GEMM) precedes each sweep.  
**Build quality**: **`ALL ZERO SPILL`** (`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`) across every kernel in `libhypergemm.a`.  
**Tests**: `HYPERGEMM_EXPECT_ALL_SCHEDULERS=0 pytest tests/ -q` → **`80 passed, 27 skipped in 2.28s`** (zero tolerances relaxed; includes real `Qwen/Qwen3-30B-A3B-FP8` layer-0 expert-0 weights at `T ∈ {1, 73, 197}`).

**Raw CSVs**:
- [bench_fused_moe.csv](bench_fused_moe.csv) (final R4, all 3 reduction modes)
- [bench_r1.csv](bench_r1.csv) (`FC1-A 64×128×64 s=4` + `TMA gather4`)
- [bench_r2.csv](bench_r2.csv) (`FC1-A 64×128×128 s=2` + `TMA gather4`)
- [bench_r3.csv](bench_r3.csv) (`FC1-B 128×64×128 s=3` + `cp.async.cg`, before L2 activation guard)
- [bench_ab_m1.csv](bench_ab_m1.csv) (`FC1-A 64×128×64 s=4` + `cp.async.cg`)
- [bench_ab_m3.csv](bench_ab_m3.csv) (`FC1-B 128×64×128 s=3` + `TMA gather4`)

---

## 1. Go/No-Go Gate Verdict (`G4a–d`, default strict `fp32_det`)

All four M4 gates **PASS** on the **default deterministic FP32 reduction path (`deterministic=True`, `fp32_det`)** with no tolerance relaxation:

| Gate | Requirement (Cold L2, BF16 out) | Final Measured (`fp32_det`) | `bf16_atomic` (opt-in) | Verdict |
|---|---|---:|---:|---|
| **G4a** | `Qwen3-30B T=8192 unif ≥ 110 TF` | **`114.1 TF`** (`5420.8 µs`) | `112.7 TF` (`5487.6 µs`) | **PASS** |
| **G4b** | `Qwen3-235B T=4096 unif ≥ 120 TF` | **`126.2 TF`** (`9805.5 µs`) | `124.5 TF` (`9937.9 µs`) | **PASS** |
| **G4b** | `DSV3-EP8 T=4096 unif ≥ 120 TF` | **`128.0 TF`** (`5638.7 µs`) | `128.3 TF` (`5622.8 µs`) | **PASS** |
| **G4b** | `DSV3-EP8 T=8192 unif ≥ 120 TF` | **`127.7 TF`** (`11301.6 µs`) | `131.7 TF` (`10959.4 µs`) | **PASS** |
| **G4c** | `Mixtral-8x7B T=1024 unif ≥ 125 TF` | **`142.4 TF`** (`5067.8 µs`) | `140.3 TF` (`5142.0 µs`) | **PASS** |
| **G4c** | `Mixtral-8x7B T=2048 unif ≥ 125 TF` | **`141.0 TF`** (`10232.7 µs`) | `140.0 TF` (`10309.6 µs`) | **PASS** |
| **G4d** | `Qwen3-30B T=1 CG ≤ 1.15×` (`131.9 µs`) | **`127.0 µs`** (`1.107×`) | `127.1 µs` (`1.108×`) | **PASS** |
| **G4d** | `T ≥ 4` mem-bound `≤ 1.10×` `sm12x_dsfp8` | **`0.976×–1.036×`** (all 7 matched rows) | `0.985×–1.028×` | **PASS** |

---

## 2. Compute-Bound End-to-End Comparison (Cold L2, `µs` / `TF`)

Baselines from Phase-2/Pre-Spec ([multimodel_fp8.csv](../prespec/multimodel_fp8.csv), [qwen3_235b_sm12x.csv](../prespec/qwen3_235b_sm12x.csv)). Note semantic differences: `cudnn_frost_mxfp8` uses **lossy UE8M0** `1×32` scales; `DeepGEMM nv_dev` is **GEMM-only (`g1+g2`)** with **lossy UE8M0** scales (no quant/route/SwiGLU/combine); `triton_fp8_bw` is **GEMM-only (`g1+g2`)** with exact FP32 scales.

| Model & Shape | `HyperGEMM` `fp32_det` (FP32, **default e2e**) | `HyperGEMM` `bf16_atomic` (FP32, opt-in e2e) | `HyperGEMM` `fp32_atomic` (FP32, e2e) | `sm12x_dsfp8` (FP32, e2e) | Speedup vs `sm12x_dsfp8` | `cudnn_frost_mxfp8` (**UE8M0**, e2e) | `DeepGEMM` (**UE8M0**, g1+g2 only) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-30B T=4096 unif` | **2895.5** (`106.8`) | 2987.0 (`103.5`) | 4007.4 (`77.2`) | 3767.3 (`82.1`) | **`1.30×`** | 2969.6 (`104.1`) | 2609.7 (`118.5`) |
| `Qwen3-30B T=4096 zipf` | **3482.0** (`88.8`) | 3424.3 (`90.3`) | 4415.5 (`70.0`) | 4495.7 (`68.8`) | **`1.29×`** | 3582.0 (`86.3`) | 3322.9 (`93.1`) |
| `Qwen3-30B T=8192 unif` | **5420.8** (`114.1`) | 5487.6 (`112.7`) | 7748.2 (`79.8`) | 7516.5 (`82.3`) | **`1.39×`** | 5602.7 (`110.4`) | 4381.7 (`141.2`) |
| `Qwen3-30B T=8192 zipf` | **6005.8** (`103.0`) | 5914.6 (`104.6`) | 8114.7 (`76.2`) | 8230.9 (`75.1`) | **`1.37×`** | 6044.7 (`102.3`) | 5163.1 (`119.8`) |
| `Qwen3-235B T=4096 unif` | **9805.5** (`126.2`) | 9937.9 (`124.5`) | 11877.9 (`104.1`) | 13811.7 (`89.6`) | **`1.41×`** | 9840.0 (`125.7`) | 8521.7 (`145.2`) |
| `Qwen3-235B T=4096 zipf` | **12524.5** (`98.8`) | 12310.5 (`100.5`) | 13772.8 (`89.8`) | 17582.1 (`70.4`) | **`1.40×`** | 12591.1 (`98.2`) | 11853.8 (`104.4`) |
| `DSV3-EP8 T=4096 unif` | **5638.7** (`128.0`) | 5622.8 (`128.3`) | 6887.9 (`104.8`) | 9332.7 (`77.3`) | **`1.66×`** | 5782.9 (`124.8`) | 4839.5 (`149.1`) |
| `DSV3-EP8 T=4096 zipf` | 7671.7 (`94.1`) | 7517.7 (`96.0`) | 8521.7 (`84.7`) | 10324.3 (`69.9`) | **`1.35×`** | 7223.3 (`99.9`) | 6410.2 (`112.6`) |
| `DSV3-EP8 T=8192 unif` | 11301.6 (`127.7`) | **10959.4** (`131.7`) | 12906.5 (`111.8`) | 17396.7 (`83.0`) | **`1.54×`** (`1.59×`) | 11220.0 (`128.6`) | 8947.7 (`161.3`) |
| `Mixtral-8x7B T=1024 unif` | **5067.8** (`142.4`) | 5142.0 (`140.3`) | 5267.5 (`137.0`) | 12808.7 (`56.3`) | **`2.53×`** | 5115.9 (`141.0`) | 5067.8 (`142.4`) |
| `Mixtral-8x7B T=1024 zipf` | 6132.6 (`117.7`) | 6147.1 (`117.4`) | 6273.7 (`115.0`) | 13429.8 (`53.7`) | **`2.19×`** | 6052.2 (`119.2`) | 5962.8 (`121.0`) |
| `Mixtral-8x7B T=2048 unif` | 10232.7 (`141.0`) | 10309.6 (`140.0`) | 10459.1 (`138.0`) | 25606.5 (`56.4`) | **`2.50×`** | 9726.3 (`148.4`) | 8924.2 (`161.7`) |
| `Mixtral-8x7B T=2048 zipf` | 11215.7 (`128.7`) | 11236.9 (`128.4`) | 11402.2 (`126.6`) | 25176.4 (`57.3`) | **`2.24×`** | 10356.1 (`139.4`) | 9856.0 (`146.4`) |

> **Headline**: Preserving **exact FP32 block scales** and **deterministic FP32 reduction**, `HyperGEMM` delivers **`1.30×–1.66×`** (uniform; `1.29×–1.66×` incl. `zipf_1.0`) over `sm12x_dsfp8` on `Qwen3`/`DeepSeek-V3` and **`2.50×–2.53×`** (uniform; `2.19×–2.53×` incl. `zipf_1.0`) on `Mixtral-8x7B` (eliminating `SM12xFp8`'s legacy half-rate `QMMA` and unswizzled L2 thrashing), while **outperforming NVIDIA's lossy `cudnn_frost_mxfp8` (`UE8M0`)** on `Qwen3-30B` (all 4 rows), `Qwen3-235B` (both rows), `DSV3-EP8 T=4096 unif`, and `Mixtral-8x7B T=1024 unif`.

---

## 3. Memory-Bound & Decode Comparison (`G4d`, Cold L2)

`T ∈ {1, 4, 16}` measured under **CUDA Graph** capture/replay (cold L2 `128 MiB` flush); `T ≥ 64` measured eager. `sm12x_dsfp8` baselines from [fi_moe_cudagraph.csv](../phase2/fi_moe_cudagraph.csv), [multimodel_fp8.csv](../prespec/multimodel_fp8.csv), [qwen3_235b_sm12x.csv](../prespec/qwen3_235b_sm12x.csv).

| Case | CG | `HyperGEMM` `fp32_det` (µs) | `bf16_atomic` (µs) | Weight BW (`GB/s`) | `sm12x_dsfp8` (µs) | Ratio (`det / sm12x`) |
|---|:-:|---:|---:|---:|---:|---:|
| `Qwen3-30B T=1` | yes | **127.0** | 127.1 | 297.3 | 114.7 | `1.107×` (`≤ 1.15×` PASS) |
| `Qwen3-30B T=4` | yes | **407.6** | 409.6 | 370.5 | 398.3 | `1.023×` (`≤ 1.10×` PASS) |
| `Qwen3-30B T=16` | yes | **1493.1** | **1486.9** | 404.5 / 406.2 | 1490.9 | `1.001×` (`0.997×` PASS) |
| `Qwen3-30B T=64` | no | **1502.4** | 1498.1 | 402.0 | — (`94.3%` BW) | — |
| `Qwen3-30B T=256` | no | **1550.0** | 1539.1 | 389.7 | 1509.6 | `1.027×` (PASS) |
| `Qwen3-30B T=1024` | no | **1664.0** | 1631.2 | 363.0 | 1606.7 | `1.036×` (PASS) |
| `Qwen3-235B T=16` | yes | **5747.7** | 5743.6 | **420.3** (`98.6%`) | — | — |
| `Qwen3-235B T=256` | no | **5879.0** | 5897.7 | 410.9 | 5876.7 | `1.000×` (PASS) |
| `Qwen3-235B T=1024` | no | **6232.2** | 6322.7 | 387.6 | 6386.7 | **`0.976×`** (BEATS) |
| `DSV3-EP8 T=16` | yes | **3424.3** | 3421.2 | 411.6 (`96.6%`) | — | — |
| `DSV3-EP8 T=512` | no | **3545.1** | 3567.1 | 397.5 | 3564.5 | **`0.995×`** (BEATS) |

> On `Qwen3-30B T=1..16 CG`, fusing `quant_1x128_bf16` and `route_small` into one parallel launch (`quant_and_route_small_kernel`, `2.94 µs`) and vectorizing `det_reduce_fp32_kernel` to `uint4` (`5.34 → 2.18 µs` at `T=1`) dropped `T=1 CG` from `133.1 → 127.0 µs`, removing any need for a separate decode megakernel. Note `Qwen3-30B T=64` vs `triton_fp8_bw` (GEMM-only): `1502.4` vs `1540.8 µs`.

---

## 4. FC1 Architecture & Gather Ablation (2×2 + R2)

All numbers below are end-to-end `fp32_det` cold L2 (`µs`), separating `FC1-A` (`64×128×64 s=4`) vs `FC1-B` (`128×64×128 s=3`, two sequential 64-col halves sharing `s_amax`) and `TMA gather4` (16/32 serial `UTMALDG.2D.GATHER4` on warp 8 lane 0) vs **128-thread producer `cp.async.cg.shared.global.L2::128B`** (synchronized with warp-8 leader 3D TMA `Bg`/`Bu` loads on the same `mbarrier` via `mbarrier_init(1 + 128)` + `mbarrier.arrive.expect_tx` + `cp.async.mbarrier.arrive.noinc.shared::cta.b64`), paired with warp-shuffle coalesced `STG.64`/`STG.128` `q1` writes.

| Case | R1 `FC1-A` `gather4` (`BK=64 s=4`) | R2 `FC1-A` `gather4` (`BK=128 s=2`) | M1 `FC1-A` `cp.async` (`BK=64 s=4`) | M3 `FC1-B` `gather4` (`BK=128 s=3`) | M2/R3 `FC1-B` `cp.async` (`BK=128 s=3`) | **R4 Final** (L2-aware dispatch) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-30B T=4096 unif` | 3385.2 | 3373.7 | 2956.3 | 3187.7 | **2888.2** | **2895.5** (`FC1-B`) |
| `Qwen3-30B T=8192 unif` | 6132.0 | 6026.6 | 5479.3 | 5875.7 | **5427.7** | **5420.8** (`FC1-B`) |
| `Qwen3-30B T=8192 zipf` | 6601.7 | 6348.0 | **5879.0** | 6358.0 | 6010.2 | 6005.8 (`FC1-B`) |
| `Qwen3-235B T=4096 unif` | 10541.1 | 10694.7 | 9976.0 | 11724.3 | **9866.9** | **9805.5** (`FC1-B`) |
| `DSV3-EP8 T=4096 unif` | 5877.8 | 5993.4 | **5626.4** | 8600.6 | 6109.7 | **5638.7** (`FC1-A`) |
| `DSV3-EP8 T=4096 zipf` | 7381.4 | 7556.3 | 7616.4 | 7411.6 | **7192.6** | 7671.7 (`FC1-A`) |
| `DSV3-EP8 T=8192 unif` | 11682.0 | 11840.0 | **11128.0** | 11123.7 | 11141.5 | 11301.6 (`FC1-A`) |
| `Mixtral T=1024 unif` | 5320.7 | 5441.1 | 5143.5 | **5013.3** | 5067.3 | **5067.8** (`FC1-B`) |
| `Mixtral T=2048 unif` | 10719.1 | 10886.5 | 10305.5 | **10021.2** | 10191.7 | **10232.7** (`FC1-B`) |

**Key negative results & engineering findings**:
1. **R2 (`FC1-A BK=128 s=2`) rejected**: while halving barriers helped `Qwen3-30B` slightly (`+1.7%`) and skewed `zipf` (`+4.0%`), `STAGES=2` starved the pipeline on larger `K` (`Qwen3-235B -1.4%`, `Mixtral -2.2%`).
2. **SM120 `TMA gather4` vs cooperative 128-thread `cp.async.cg`**: on `FC1-A` (`64×128`), replacing 16 serial `UTMALDG.2D.GATHER4` calls on warp 8 lane 0 with 128-thread `cp.async.cg.L2::128B` (plus coalesced `STG.64`/`STG.128` `q1` writes) gave **`+11.9%` to `+14.5%`** on `Qwen3-30B` (`3385→2956`, `6132→5479 µs`) and **`+5.7%`** on `Qwen3-235B` (`10541→9976 µs`). On `FC1-B` (`128×64`), `gather4` (`32` serial instructions/stage) collapsed to **`8600.6 µs`** on `DSV3-EP8 T=4096`, whereas `cp.async.cg` ran in `6109.7 µs` (`+40.8%`). Explicit token scatter (`a1_perm`) was unnecessary (`Qwen3-30B T=8192` alone would pay `~315 µs` to write `134 MB` to DRAM).
3. **L2-aware `FC1-A` vs `FC1-B` dispatch**: `FC1-B` halves `W1` loads vs `BM=64` (winning on `Qwen3-30B`, `Qwen3-235B`, and `Mixtral` where `a1_q ≤ 16.8 MB`), but reads `a1_q` twice per 128-col output block. When `T * H > 0.75 * l2_bytes` (`DSV3-EP8 T=4096`: `a1_q = 29.4 MB > 25.2 MB`, `W1_expert = 29.4 MB`), reloading `a1_q` thrashes L2 (`6109.7` vs `5626.4 µs`, `-7.9%`). Dispatching `FC1-B` iff `bm >= 128 && T * H <= 0.75 * l2_bytes` (else `FC1-A`) is parameterized strictly by hardware `l2_bytes` with zero model hardcoding. (Honest trade-off: `DSV3-EP8 T=4096 zipf` is `7671.7` vs `7192.6 µs` on `FC1-B` because skewed experts exceed `M=256` and benefit from `BM=128` weight reuse; left as-is to stay simple and static-dispatch.)
4. **Spill elimination under `setmaxnreg`**: placing `s_tok[BM]` in SMEM (`named_barrier_sync(2, 128)`) eliminated `56–104 B` of producer spill inside the 40-reg `setmaxnreg.dec` region; storing compact `int32_t tok0/tok1` instead of 64-bit scale pointers across the `half` loop eliminated the final `8 B` `STL.64` in `FC1-B`.

---

## 5. `nsys` Per-Kernel Breakdown & Reduction Modes (`Qwen3-30B T=8192 unif`)

Measured on realistic Gaussian `quant_fp8_128x128` weights (`3` calls per mode, `0` `cudaMemcpyDtoH`, `1` `cudaStreamSynchronize` from the trailing Python sync):

| Kernel | Median (`µs`) | Notes |
|---|---:|---|
| `quant_1x128_bf16_kernel` | `116.7` | Skipped for pre-quant FP8-in (solo delta `110.2 µs` saved on `Qwen3-30B T=8192`) |
| `route_{zero,hist,prefix,scatter}` | `42.0` | `1.5 + 14.4 + 9.4 + 16.7 µs` (all-GPU, 0 CPU sync) |
| `fc1_b_swiglu_quant_kernel` | `3189.7` (`min 3026.7`) | Down from R1 `3843.6 µs` (`-653.9 µs`, **`1.205×`**); includes SwiGLU + `1×128` quant |
| `fc2` (`WriteBf16`) + `det_reduce_fp32` | `1527.7 + 708.2` = **`2235.9`** | `det_reduce` improved from `759.6 → 708.2 µs` via `uint4` (`~426 GB/s`) |
| `fc2` (`Bf16Atomic`, opt-in) | **`2146.8`** (+ memset) | Native `RED.ADD.NOFTZ.BF16x2`; roughly ties `fp32_det` end-to-end |
| `fc2` (`Fp32Atomic`) + `cast` | `4147.7 + 199.0` (+ memset) = `4346.7+` | **`1.94×` slower** than `fp32_det` (`67.1 MB` FP32 scratch > 32 MiB L2 → scattered DRAM RMW) |

> **Why `fp32_det` is both safer and faster than `fp32_atomic`**: deterministic `fp32_det` writes contiguous `BF16` rows and performs a coalesced streaming FP32 top-k gather at `~100%` DRAM bandwidth, avoiding L2-thrashing scalar FP32 atomics and remaining within `~0–3%` of `bf16_atomic` (even beating `bf16_atomic` on uniform `Qwen3-30B/235B` and `Mixtral` because it avoids `cudaMemsetAsync` + atomic serialization).

---

## 6. Numerical Accuracy

All runs use exact IEEE-754 `expf`, `div.rn.f32`, and FP32 block-scale promotion (`--use_fast_math` OFF).

| Workload | `fp32_det` `rel_l2` (cos) | `fp32_atomic` `rel_l2` (cos) | `bf16_atomic` `rel_l2` (cos) |
|---|---:|---:|---:|
| Real `Qwen3-30B-A3B-FP8` e0 (`T=73`, `FC1-A`) | `1.665e-3` (`0.9999986`) | `1.665e-3` (`0.9999986`) | `1.665e-3` (`0.9999986`) |
| Real `Qwen3-30B-A3B-FP8` e0 (`T=197`, `FC1-B`) | `1.662e-3` (`0.9999986`) | `1.662e-3` (`0.9999986`) | `1.662e-3` (`0.9999986`) |
| Synthetic `E=16, k=8, T=256, H=256, I=256` | `2.344e-3` (`0.9999972`) | `1.671e-3` (`0.9999986`) | `3.898e-3` (`0.9999924`) |

> **PyTorch CUDA scalar-division 1-ULP note**: during M4 testing, `quant_1x128_bf16_kernel` achieved `0` scale/quant diffs against both FP64→FP32 and CUDA tensor-tensor `div.rn.f32`, whereas PyTorch's scalar `denom / 448.0` and `448.0 / denom` introduced 1-ULP differences (e.g., `1.53125 / 448.0 = 0x3b600000` exact vs `0x3b600001` in PyTorch). `tests/ref.py:quant_fp8_1x128` was updated to use tensor-tensor `torch.tensor(448.0)` so the reference matches exact IEEE-754 rounding without relaxing any test tolerance.
