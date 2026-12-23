# M2 Experiment Report: Ragged Contiguous & Masked Grouped FP8 GEMM

- **GPU**: NVIDIA GeForce RTX 5060 Ti (SM120, `36 SMs`, `32 MiB` L2, `101,376 B` opt-in SMEM), CUDA `13.1.115`, AOT `-gencode=arch=compute_120f,code=sm_120f`, `--use_fast_math` OFF.
- **Design**: Reuses M1's warp-specialized `384 thr` (`40r/232r`) `QMMA.SF(0x7F)` mainloop ([mainloop_fp8_sm120.cuh](../../../csrc/kernels/mainloop_fp8_sm120.cuh)) with **single global 2D TMA descriptor** for `A` (3D for `masked`) and **3D TMA descriptor** for `B` (**zero runtime tensormap updates**, zero CPU sync, CUDA Graph safe). Arbitrary ragged `m_i` (no `M`-padding required) are handled by epilogue `row < row_end` predication and `last_r` clamped `a_scale` loads. Persistent `grid = sm_count` CTA scan advances monotonically over `m_offsets` / `masked_m` with per-expert 1D M-group L2 swizzle.
- **Register & Spill Audit (`-Xptxas=-v`)**: **All 16 M2 entry kernels** (`4 BM ∈ {16,32,64,128} × 2 dtypes {BF16,FP32} × {contiguous,masked}`) compiled with **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`168` static regs before dynamic `setmaxnreg` `40r/232r` split).
- **Correctness**: `59 / 59` tests pass at M2 commit (`tests/test_m0_smoke.py`, `tests/test_dense.py`, `tests/test_grouped.py`; expanded in M3 hardening with `721` and `masked` CUDA Graph replay), including **empirical `0-ULP` bitwise equality on SM120** vs `fp8_gemm_nt_legacy_ref` (FP32, legacy `QMMA.16832.F32`) across `auto` and `static_{128,64,32,16}`, ragged `m_i ∈ {0,1,7,16,63,64,65,127,128,129,264}`, all-zero experts, `m_offsets[E] < M_cap`, **cross-expert NaN isolation** (`0x7F` NaN injected in expert `e+1` row 0 yields 0 NaNs in expert `e`), all 3 `a_scale` layouts (`MK`/`KM`/strided `(1, M_pad)`), both `b_scale` layouts (`NK`/`KN`), `masked` grouped GEMM, and **CUDA Graph capture/replay** with mutated `m_offsets` (plus mutated `masked_m` added in review-hardening).

## 1. Ragged Contiguous Grouped GEMM vs Baselines (Cold L2 `128 MiB`, BF16 out)

HyperGEMM data from [bench_grouped.csv](bench_grouped.csv) (GEMM-only `g1 + g2`, exact FP32 block scale). `Triton` (exact FP32 block scale, GEMM-only) and `DeepGEMM nv_dev` (`7292e7bd`, **lossy `UE8M0` scale**, GEMM-only, requires padded `M`) baselines from archived [multimodel_fp8.csv](../prespec/multimodel_fp8.csv).

> **Thermal / TDP Clock Note**: `bench_grouped.py` ran sequentially without interleaving. NVML started at `2580 MHz, 18.4 W, 32 °C` and reached `2497 MHz, 179.8 W, 62 °C` (180 W board TDP) at the end. On compute-bound rows where `auto` and `static_128` execute the identical `Cfg128` kernel, `auto` ran first ~3–5% faster before TDP droop (`e.g. mixtral T=1024 unif g1: 3008 vs 3164 µs`). Both `auto` and `static_128` are listed transparently below; speedup columns `vs Triton` / `vs DeepGEMM` use `min(auto, static_128)` (where `auto` and `static_128` differ by `< 0.4%` on `mixtral T=2048 zipf_1.0`, `auto` alone is `1.74×` / `0.96×`). M3 ablations use steady-state TDP warmup + interleaved rounds + per-row NVML logging.

| Workload (`dist`, `pad128%`) | HyperGEMM `auto` `g1+g2` (TF) | HyperGEMM `static_128` `g1+g2` (TF) | `Triton` FP32 GEMM (TF) | vs `Triton` | `DeepGEMM nv_dev` lossy UE8M0 (TF) | vs `DeepGEMM` |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3_30b T=1024 unif` (100%*) | `1703.9 µs` (`45.4`) | `1712.6 µs` (`45.1`) | `1627.1 µs` (`47.5`) | `0.95×` | `1803.3 µs` (`42.9`) | `1.06×` |
| `qwen3_30b T=4096 unif` (0%) | `2412.5 µs` (**`128.2`**) | `2439.7 µs` (`126.8`) | `3444.7 µs` (`89.8`) | **`1.43×`** | `2609.7 µs` (`118.5`) | **`1.08×`** |
| `qwen3_30b T=4096 zipf_1.0` (23.4%) | `2950.7 µs` (**`104.8`**) | `2960.4 µs` (`104.5`) | `3938.3 µs` (`78.5`) | **`1.33×`** | `3322.9 µs` (`93.1`) | **`1.13×`** |
| `qwen3_30b T=8192 unif` (0%) | `4224.1 µs` (**`146.4`**) | `4298.8 µs` (`143.9`) | `6847.5 µs` (`90.3`) | **`1.62×`** | `4381.7 µs` (`141.2`) | **`1.04×`** |
| `qwen3_30b T=8192 zipf_1.0` (11.7%) | `4742.1 µs` (**`130.4`**) | `4840.5 µs` (`127.8`) | `7222.3 µs` (`85.6`) | **`1.52×`** | `5163.1 µs` (`119.8`) | **`1.09×`** |
| `qwen3_235b T=4096 unif` (0%) | `8238.1 µs` (**`150.1`**) | `8444.5 µs` (`146.5`) | `13564.9 µs` (`91.2`) | **`1.65×`** | `8521.7 µs` (`145.2`) | **`1.03×`** |
| `qwen3_235b T=4096 zipf_1.0` (23.4%) | `11162.1 µs` (**`110.8`**) | `11145.7 µs` (`111.0`) | `15460.4 µs` (`80.0`) | **`1.39×`** | `11853.8 µs` (`104.4`) | **`1.06×`** |
| `dsv3_ep8 T=4096 unif` (0%) | `4675.1 µs` (**`154.3`**) | `4804.2 µs` (`150.2`) | `8198.1 µs` (`88.0`) | **`1.75×`** | `4839.5 µs` (`149.1`) | **`1.04×`** |
| `dsv3_ep8 T=4096 zipf_1.0` (20.3%) | `6173.7 µs` (**`116.9`**) | `6196.3 µs` (`116.5`) | `9231.4 µs` (`78.2`) | **`1.50×`** | `6410.2 µs` (`112.6`) | **`1.04×`** |
| `dsv3_ep8 T=8192 unif` (0%) | `9325.1 µs` (`154.8`) | `9316.4 µs` (`154.9`) | `16156.7 µs` (`89.3`) | **`1.73×`** | `8947.7 µs` (`161.3`) | `0.96×` |
| `mixtral_8x7b T=1024 unif` (0%) | `4659.2 µs` (**`154.9`**) | `4814.9 µs` (`149.9`) | `8411.1 µs` (`85.8`) | **`1.81×`** | `5067.8 µs` (`142.4`) | **`1.09×`** |
| `mixtral_8x7b T=1024 zipf_1.0` (12.5%) | `5766.1 µs` (**`125.1`**) | `5788.7 µs` (`124.6`) | `9282.6 µs` (`77.7`) | **`1.61×`** | `5962.8 µs` (`121.0`) | **`1.03×`** |
| `mixtral_8x7b T=2048 unif` (0%) | `9306.1 µs` (`155.1`) | `9282.6 µs` (`155.5`) | `16801.8 µs` (`85.9`) | **`1.81×`** | `8924.2 µs` (`161.7`) | `0.96×` |
| `mixtral_8x7b T=2048 zipf_1.0` (6.2%) | `10229.3 µs` (`141.1`) | `10190.9 µs` (`141.6`) | `17793.0 µs` (`81.1`) | **`1.75×`** | `9856.0 µs` (`146.4`) | `0.97×` |

\* `qwen3_30b T=1024 uniform` has `m_i = 64` (memory-bound; `604 MB / 576 MiB` weights, `auto` selects `Cfg64`). Note `mixtral_8x7b T=1024 unif` `g1` alone is `3008.0 µs` (`159.9 TF`, `static_128` steady-state `3164.2 µs` / `152.0 TF`), vs `CUTLASS 87b` legacy `QMMA` `4962.2 µs` / `96.94 TF` ([cutlass_fp8_bw.csv](../phase2/cutlass_fp8_bw.csv); `1.65×` / `1.57×`).

### Key Observations for M3
1. **Why exact-FP32 HyperGEMM beats lossy `DeepGEMM nv_dev` on 11/14 rows (incl. all `Qwen3-30B`, `Qwen3-235B`, and `T=4096` skewed rows)**: zero `M`-padding, zero runtime tensormap updates, `0 B` spill `128×128×128 s=3` mainloop, XOR offset folding, `kb+1` scale prefetch, and per-expert L2 swizzle. On the three largest rows (`dsv3_ep8 T=8192 unif`, `mixtral T=2048 unif/zipf_1.0`), both are deeply compute-bound at steady-state 180 W TDP (`96–97%` of lossy `DeepGEMM`, reflecting the `K=128` FP32 promotion FFMAs).
2. **Skew penalty remains large** under static `BM=128`:
   - `qwen3_235b T=4096`: `+32.0%` (`8444 → 11146 µs`, `pad128 = 23.4%`)
   - `dsv3_ep8 T=4096`: `+29.0%` (`4804 → 6196 µs`, `pad128 = 20.3%`)
   - `mixtral T=1024`: `+20.2%` (`4815 → 5789 µs`, `pad128 = 12.5%`) — excess over `pad128` comes from cold experts (`m_i ∈ [94, 125]`, exact counts `[757, 376, 251, 188, 150, 125, 107, 94]`) dropping into DRAM-bound AI (`112 MiB` weight/expert) plus `choose_group_m` power-of-2 restriction (`cands={1,2,4,8,16}`) splitting `e_mt=6` into `4+2` (2 DRAM passes over `112 MiB`).
   - `qwen3_30b T=4096`: `+21.3%` (`2440 → 2960 µs`, `pad128 = 23.4%`)
   - Note that `static_64` nearly ties `static_128` on `qwen3_235b T=4096 zipf_1.0` (`11281` vs `11146 µs`, `+1.2%`) and `dsv3_ep8 T=4096 zipf_1.0` (`6352` vs `6196 µs`, `+2.5%`), motivating M3's mixed `BM=128/64/32` scheduler ablation (`S0–S3`).

## 2. Masked vs Contiguous Parity (Steady-State TDP, Interleaved 3 Rounds, Cold L2)

Data from [bench_masked_parity.csv](bench_masked_parity.csv) (reproducible via [bench_masked_parity.py](../../../benchmarks/bench_masked_parity.py)).

| Case (`E × m_active / max_M, N, K`) | Contiguous cold (TF) | Masked cold (TF) | Ratio (`masked / contig`) | NVML |
|---|---:|---:|---:|---|
| `qwen3_30b_T4096_g1` (`128×256/256, 1536, 2048`) | `1495.1 µs` (`137.9`) | `1498.1 µs` (`137.6`) | **`1.002×`** | `2587 MHz, 86 W` |
| `qwen3_30b_T8192_g1` (`128×512/512, 1536, 2048`) | `2735.1 µs` (`150.7`) | `2743.3 µs` (`150.3`) | **`1.003×`** | `2467 MHz, 176 W` |
| `dsv3_ep8_T4096_g1` (`32×256/256, 4096, 7168`) | `3119.1 µs` (`154.2`) | `3130.4 µs` (`153.7`) | **`1.004×`** | `2422 MHz, 176 W (pwr cap)` |
| `dsv3_ep8_T8192_g1` (`32×512/512, 4096, 7168`) | `6050.8 µs` (`159.0`) | `6054.9 µs` (`158.9`) | **`1.001×`** | `2437 MHz, 181 W (pwr cap)` |
| `mixtral_T1024_g1` (`8×256/256, 28672, 4096`) | `3155.0 µs` (`152.5`) | `3158.0 µs` (`152.3`) | **`1.001×`** | `2407 MHz, 177 W` |
| `dsv3_ep8_decode_m16_pad128` (`32×16/128, 4096, 7168`) | `2327.6 µs` (`12.9`, `404 GB/s` weights-only) | `2440.2 µs` (`12.3`) | **`1.048×`** | `2842 MHz, 158 W` |

## 3. Gate `G2` Verdict
**PASSED** across all criteria:
- `Qwen3-30B T=8192`: `146.4 TF` (`auto`) / `143.9 TF` (`static_128`) `≥ 115 TF`
- `DSV3-EP8 T=8192`: `154.9 TF` `≥ 130 TF`
- `Mixtral-8x7B T=1024 g1`: `159.9 TF` (`auto`) / `152.0 TF` (`static_128`) `≥ 125 TF`
- `masked / contiguous`: `1.001×–1.048×` `≤ 1.10×`
