# M1 Experiment Report: Dense `fp8_gemm_nt` (`QMMA.SF(0x7F)`)

- **GPU**: NVIDIA GeForce RTX 5060 Ti (SM120, `36 SMs`, `32 MiB` L2, `101,376 B` opt-in SMEM), CUDA `13.1.115`, Driver `595.112.07`, AOT `-gencode=arch=compute_120f,code=sm_120f` (compiled cleanly and verified on RTX 5060 Ti; `--use_fast_math` OFF).
- **SASS Verification**: Confirmed `QMMA.SF.16832.F32.E4M3.E4M3.E8` (`464` instances across variants) and dynamic `USETMAXREG.DEALLOC.CTAPOOL 0x28` (40 regs producer warpgroup) / `USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xe8` (232 regs math warpgroups).
- **Correctness**: `49 / 49` tests pass (`tests/test_m0_smoke.py`, `tests/test_dense.py`), including **empirical `0-ULP` bitwise equality on SM120** against `legacy_qmma_ref` (`QMMA.16832.F32`) (not PTX-guaranteed on untested silicon such as SM121) across `M ∈ {1, 7, 16, 17, 64, 128, 129, 257}`, all 6 variants `V0..V5`, all 3 zero-copy `a_scale` layouts (`MK`, `KM`, strided `(1, M_pad)`), both `b_scale` layouts (`NK`, `KN`), square-shape disambiguation (`M=16, K=2048` and `N=K=512`), OOB canary, `M=0`, NaN propagation, and FP64 tolerances (`rel_l2 ≤ 1e-5` FP32, `≤ 3e-3` BF16).
- **Profiling Note**: `RmProfilingAdminOnly=1` (non-root `ncu` unavailable without admin toggle); diagnosis used `-Xptxas=-v`, `cuobjdump -sass`, NVML clock/power readings, and controlled variant ablations.

## 1. Optimization Rounds & Ablation

| Round | Change | `sq_4096` MK / KM cold (TF) | `sq_8192` MK / KM cold (TF) | `dsv3_lin_M4096` MK cold (TF) | Spills (`V0` / others) |
|---|---|---:|---:|---:|---|
| **R1** | Warp-specialized `384 thr` (`40r/232r`), `V0` `128×128×128 s=3` (98.4 KiB), TMA `B128`, `ldmatrix.x4` double-buffered within stage, `24` precomputed `a_off/b_off` regs, per-`kb` `__ldg` scales | `161.7` / — | `159.8` / — | `159.5` | `0 B` / `0 B` |
| **R2** | Cross-stage `prefetch_stage_k0` overlapped with `K=128` FP32 `fmaf` promotion | `161.7` / `153.1` | `158.8` / `151.0` | `160.2` | `8 B` (`V0/V3/V4`) |
| **R3** | Shrink `a_off/b_off` from 24 to 6 regs via `base ^ (ks << 5)` XOR + `kb+1` scale prefetch with pointer increment (`sa_ptr += as_sk`) | **`165.5` / `162.5`** | **`162.0` / `160.6`** | **`163.8`** | **`0 B` (`V0/V1/V2/V5`)** / `8 B` (`V3/V4`, 2 32-bit regs spilled before `setmaxnreg`; `0 B` inside inner K-loop) |

- **R1 Tile/Stage Ablation (`sq_4096` MK cold, `bench_r1.csv`)**: `V0 (128×128×128 s=3)` **`161.7 TF`** > `V1 (128×128×64 s=6)` `148.8 TF` (`-8.0%`, 2× barrier/TMA ops per `K=128`) > `V3 (64×128×128 s=4)` `135.2 TF` > `V2 (128×64×128 s=4)` `129.1 TF` > `V4 (32×128×128 s=4)` `103.2 TF` > `V5 (16×128×128 s=5)` `60.9 TF`. For `M ≤ 16`, `V5` wins (`33.8 µs` vs `37.9 µs` on `qwen3_qkv_M1`).
- **Why R3 boosted `KM` by `+9.4–9.6 TF`**: In `KM` layout (`as_sk = M`), consecutive `kb` accesses jump `4·M` bytes (`16 KiB` at `M=4096`); prefetching `kb+1` scales before the 64 `QMMA.SF` ops hides L1/L2 latency and removes `int64` loop-body `IMAD`s.

## 2. Final M1 R3 vs Baselines (Cold L2 `128 MiB`, BF16 out, `bench_r3.csv`)

NVML at end of sweep: `2662 MHz, 174.7 W, 62 °C, throttle=0x0` (start `2580 MHz`; during `sq_8192` power hits near 180 W board TDP).

| Shape (`M×N×K`) | HyperGEMM MK (cold) | HyperGEMM KM (cold) | `FlashInfer CUTLASS` FP32 (best K/MN) | Speedup vs FI FP32 | `DeepGEMM nv_dev` (lossy UE8M0) | % of DeepGEMM |
|---|---:|---:|---:|---:|---:|---:|
| `sq_2048` (`2048³`) | `129.1 µs` (**133.1 TF**) | `128.0 µs` (**134.2 TF**) | `206.8 µs` (83.1 TF) | **1.62×** | `131.1 µs` (131.0 TF) | **102.4%** |
| `sq_4096` (`4096³`) | `830.7 µs` (**165.5 TF**, hot 169.6) | `845.8 µs` (**162.5 TF**) | `1436.2 µs` (95.7 TF) | **1.73×** | `819.2 µs` (167.8 TF) | **98.6%** |
| `sq_8192` (`8192³`) | `6787.1 µs` (**162.0 TF**) | `6847.5 µs` (**160.6 TF**) | `11193.3 µs` (98.2 TF) | **1.65×** | `6594.6 µs` (166.7 TF) | **97.2%** |
| `qwen3_qkv_M1` (`1×5120×2048`) | `34.8 µs` | **`33.8 µs`** | `34.8 µs` | 1.03× | `43.0 µs` | **127.2%** |
| `qwen3_qkv_M16` (`16×5120×2048`) | **`34.8 µs`** | `36.9 µs` | `34.8 µs` | 1.00× | `43.0 µs` | **123.6%** |
| `qwen3_qkv_M64` (`64×5120×2048`) | **`42.1 µs`** | `42.7 µs` | `41.0 µs` | 0.97× | `47.1 µs` | **111.9%** |
| `qwen3_qkv_M256` (`256×5120×2048`) | `59.4 µs` (90.4 TF) | **`59.3 µs` (90.5 TF)** | `81.9 µs` (65.5 TF) | **1.38×** | `60.4 µs` (88.9 TF) | **101.8%** |
| `qwen3_qkv_M1024` (`1024×5120×2048`) | **`148.6 µs` (144.5 TF)** | `149.5 µs` (143.6 TF) | `235.5 µs` (91.2 TF) | **1.58×** | `143.4 µs` (149.8 TF) | **96.5%** |
| `qwen3_qkv_M4096` (`4096×5120×2048`) | **`550.9 µs` (155.9 TF)** | `553.0 µs` (155.3 TF) | `919.6 µs` (93.4 TF) | **1.67×** | `532.5 µs` (161.3 TF) | **96.7%** |
| `qwen3_235_qkv` (`4096×9216×4096`) | **`1893.4 µs` (163.3 TF)** | `1972.0 µs` (156.8 TF) | `3165.2 µs` (97.7 TF) | **1.67×** | `1794.0 µs` (172.4 TF) | **94.7%** |
| `dsv3_lin_M1024` (`1024×7168×7168`) | **`673.3 µs` (156.3 TF)** | `681.0 µs` (154.5 TF) | `1114.1 µs` (94.4 TF) | **1.65×** | `634.9 µs` (165.7 TF) | **94.3%** |
| `dsv3_lin_M4096` (`4096×4096×7168`) | **`1467.9 µs` (163.8 TF)** | `1517.1 µs` (158.5 TF) | `2501.6 µs` (96.1 TF) | **1.70×** | `1415.2 µs` (170.0 TF) | **96.4%** |
| `mixtral_gup_M256` (`256×28672×4096`) | **`411.7 µs` (146.1 TF)** | `419.9 µs` (143.2 TF) | `647.2 µs` (92.9 TF) | **1.57×** | `415.8 µs` (144.6 TF) | **101.0%** |
| `mixtral_gup_M512` (`512×28672×4096`) | **`747.5 µs` (160.9 TF)** | `759.8 µs` (158.3 TF) | `1237.0 µs` (97.2 TF) | **1.65×** | `718.8 µs` (167.3 TF) | **96.2%** |

## 3. Gate `G1` Verdict
**PASSED** with large margin (`8192³`: `162.0 / 160.6 TF ≥ 135 TF`; `4096³`: `165.5 / 162.5 TF ≥ 130 TF`; core hypothesis #1 — converting `QMMA.SF(0x7F)` microbenchmark throughput into real GEMM speedup while keeping `0-ULP` exact FP32 scale semantics — is **verified**).
