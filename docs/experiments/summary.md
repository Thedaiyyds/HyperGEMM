# HyperGEMM Experiment Summary (M1–M5)

All local measurements were collected on **NVIDIA GeForce RTX 5060 Ti 16 GB** (Blackwell SM120, `36 SMs`, `32 MiB` L2, `101,376 B` opt-in SMEM, `426.1 GB/s` empirical DRAM BW, `180 W` board TDP, Driver `595.112.07`, CUDA `13.1.115`, `g++ 15.2.0`, PyTorch `2.15.0+cu132`, AOT `sm_120f`, `--use_fast_math` **OFF**, `ALL ZERO SPILL`).

> **Environment profiling notes**:
> - `RmProfilingAdminOnly=1`: non-root `ncu` hardware counter collection was unavailable; bottleneck diagnosis used `nsys`, `-Xptxas=-v`, `cuobjdump -sass`, NVML telemetry, and controlled ablations.
> - `libdw-dev` was not installed, so archived `DeepGEMM nv_dev` (`7292e7bd`) baselines were compiled with a scratch stub header (does not affect GPU kernel SASS).
> - **Thermal / TDP clock-droop note**: On heavy compute-bound rows (`8192³`, `DSV3-EP8 T=8192`, `Mixtral T=1024/2048`), the RTX 5060 Ti reaches its `180 W` board TDP and clocks droop from `~2850 MHz` to `~2400–2660 MHz`. M2 ran policies sequentially without interleaving (so both `auto` and `static_128` are shown transparently; `auto` ran `~3%` warmer-free first); M3 (3 interleaved rounds, `±0.3%` noise floor) and M4 both run steady-state TDP warmup (`250×` / `150×` `4096³` BF16 GEMM) and log per-row NVML telemetry.
> - **Cloud-pending**: Full `vLLM` `Qwen/Qwen3-30B-A3B-FP8` E2E serving (requires `1× RTX PRO 6000 Blackwell 96 GB` or `2× RTX 5090` TP=2; exact HF safetensors = `30.217 GiB` + overhead) has **not** been executed yet.

---

## 1. Milestone Gate Summary

| Milestone | Gate | Status | Headline Result (Cold L2 `128 MiB`, BF16 out) | Detailed Report |
|---|---|---|---|---|
| **M1 Dense** | `G1` | **PASS** | `4096³`: `165.5 / 162.5 TF` (MK/KM), `8192³`: `162.0 / 160.6 TF` (`1.65–1.73×` vs FI CUTLASS FP32; `97–102%` of lossy DeepGEMM UE8M0). Post-fence: `165.3 / 162.5 TF`. | [m1_dense/report.md](m1_dense/report.md) |
| **M2 Grouped** | `G2` | **PASS** | `Qwen3-30B T=8192`: `146.4 / 143.9 TF`, `DSV3-EP8 T=8192`: `154.9 TF`, `Mixtral T=1024 g1`: `159.9 / 152.0 TF` (vs CUTLASS `96.9 TF`). Beats lossy DeepGEMM on `11/14` rows. `masked/contig`: `1.001×–1.048×`. | [m2_grouped/report.md](m2_grouped/report.md) |
| **M3 Scheduler** | `G3` | **PASS (parsimony → `S0`)** | Spec skewed `g1+g2` geomean (`n=11`): `S1=1.0090×`, `S2=0.9927×`, `S3=1.0234×` (`+1.43%` over `S1` `< 3%` bar; `g1`-only `1.0375×`, Mixtral up to `1.0602×`, `Sage-A1.5` up to `1.0397×`). Default stays `S0`; `S1–S3` behind CMake flag. | [m3_scheduler/report.md](m3_scheduler/report.md) |
| **M4 Fused MoE** | `G4a–d` | **PASS (all on `fp32_det`)** | `Qwen3-30B T=8192`: `114.1 TF` (`1.39×`), `Qwen3-235B T=4096`: `126.2 TF` (`1.41×`), `DSV3-EP8 T=4096/8192`: `128.0 / 127.7 TF` (`131.7` `bf16_atomic`, `1.66× / 1.54×`), `Mixtral T=1024/2048`: `142.4 / 141.0 TF` (`2.53× / 2.50×`), `T=1 CG`: `127.0 µs` (`1.107×`), `T≥4`: `0.976×–1.036×`. | [m4_fused_moe/report.md](m4_fused_moe/report.md) |
| **M5 Packaging & Adapters** | Local | **PASS** | `pyproject.toml` + `setup.py` wheel/editable build, real `FlashInfer 0.7.8` `MoERunner` adapter verified, `vLLM@8d681637` adapter + `patches/vllm_register.diff` verified against local mock & `patch --dry-run`. | `tests/test_adapters.py` |
| **M5 Cloud E2E** | E2E | **PENDING** | Ready to run via [`benchmarks/e2e_vllm_qwen3.sh`](../../benchmarks/e2e_vllm_qwen3.sh) on `1× RTX PRO 6000 Blackwell 96 GB` (awaiting user confirmation for cloud rental). | — |

---

## 2. M4 Fused MoE Consolidated Table (Exact FP32 vs Reference Baselines)

Cold L2 (`128 MiB` flush), `µs` (`TF`). Note: `cudnn_frost_mxfp8` uses **lossy UE8M0**; `DeepGEMM nv_dev` is **GEMM-only (`g1+g2`)** with **lossy UE8M0**.

| Model & Shape | `HyperGEMM` `fp32_det` | `HyperGEMM` `bf16_atomic` | `sm12x_dsfp8` (FP32) | vs `sm12x_dsfp8` | `cudnn_frost_mxfp8` (UE8M0) | `DeepGEMM` (UE8M0, g1+g2) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-30B T=4096 unif` | **2895.5** (`106.8`) | 2987.0 (`103.5`) | 3767.3 (`82.1`) | `1.30×` | 2969.6 (`104.1`) | 2609.7 (`118.5`) |
| `Qwen3-30B T=8192 unif` | **5420.8** (`114.1`) | 5487.6 (`112.7`) | 7516.5 (`82.3`) | `1.39×` | 5602.7 (`110.4`) | 4381.7 (`141.2`) |
| `Qwen3-30B T=8192 zipf` | **6005.8** (`103.0`) | 5914.6 (`104.6`) | 8230.9 (`75.1`) | `1.37×` | 6044.7 (`102.3`) | 5163.1 (`119.8`) |
| `Qwen3-235B T=4096 unif` | **9805.5** (`126.2`) | 9937.9 (`124.5`) | 13811.7 (`89.6`) | `1.41×` | 9840.0 (`125.7`) | 8521.7 (`145.2`) |
| `Qwen3-235B T=4096 zipf` | **12524.5** (`98.8`) | 12310.5 (`100.5`) | 17582.1 (`70.4`) | `1.40×` | 12591.1 (`98.2`) | 11853.8 (`104.4`) |
| `DSV3-EP8 T=4096 unif` | **5638.7** (`128.0`) | 5622.8 (`128.3`) | 9332.7 (`77.3`) | `1.66×` | 5782.9 (`124.8`) | 4839.5 (`149.1`) |
| `DSV3-EP8 T=8192 unif` | 11301.6 (`127.7`) | **10959.4** (`131.7`) | 17396.7 (`83.0`) | `1.54×` / `1.59×` | 11220.0 (`128.6`) | 8947.7 (`161.3`) |
| `Mixtral-8x7B T=1024 unif` | **5067.8** (`142.4`) | 5142.0 (`140.3`) | 12808.7 (`56.3`) | `2.53×` | 5115.9 (`141.0`) | 5067.8 (`142.4`) |
| `Mixtral-8x7B T=2048 unif` | 10232.7 (`141.0`) | 10309.6 (`140.0`) | 25606.5 (`56.4`) | `2.50×` | 9726.3 (`148.4`) | 8924.2 (`161.7`) |

---

## 3. Reproducibility Commands

```bash
# Tests (default release build, ALL_SCHED=OFF)
HYPERGEMM_EXPECT_ALL_SCHEDULERS=0 PYTHONPATH=python:. pytest tests/ -q

# Verify zero libtorch dependency in static C++/CUDA library
nm build/libhypergemm.a | grep -iE "c10::|at::|torch::" || echo "CLEAN"

# Benchmarks
PYTHONPATH=python:. python benchmarks/bench_dense.py
PYTHONPATH=python:. python benchmarks/bench_grouped.py
PYTHONPATH=python:. python benchmarks/bench_masked_parity.py
PYTHONPATH=python:. python benchmarks/bench_fused_moe.py --out docs/experiments/m4_fused_moe/bench_fused_moe.csv

# M3 scheduler ablation (requires -DHYPERGEMM_ENABLE_ALL_SCHEDULERS=ON)
PYTHONPATH=python:. python benchmarks/bench_scheduler.py
```

Archived Phase-1, Phase-2, and Pre-Spec spike datasets & reports are retained under [`phase1/`](phase1/), [`phase2/`](phase2/), and [`prespec/`](prespec/).
