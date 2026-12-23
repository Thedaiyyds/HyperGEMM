# HyperGEMM

**Research Preview (`0.1.0.dev0`)** · **Apache-2.0** · **NVIDIA Blackwell `SM120` / `SM121`** · **CUDA `≥ 13.1`**

Standalone, lightweight CUDA C++ / Inline PTX operator library for **exact FP32-scale DeepSeek-style Block FP8** (`E4M3FN`, `1×128` activation, `128×128` weight) **Dense GEMM**, **Ragged Contiguous & Masked Grouped GEMM**, and **Fused MoE** on consumer and workstation NVIDIA Blackwell GPUs, with `TORCH_LIBRARY` bindings and thin out-of-tree adapters for `vLLM` and `FlashInfer`.

> **Research Preview Notice**: Feature development is frozen on SM120 FP8 v1. All empirical logs are published verbatim — including low-concurrency serving regressions, a prefill TTFT regression, unresolved M7 cloud strict parity failures against lossy `UE8M0` baselines, and host-restricted `ncu` profiling. This release is **not** a production-hardened stable release, **not** a proof of live full-model numerical equivalence with vLLM's default `UE8M0` stack, and **not** a universal SOTA claim across all shapes or concurrencies.

## At a Glance

- **Supported Hardware & Build Stack**:
  - **Tested on silicon (`SM120`)**: NVIDIA GeForce RTX 5060 Ti 16 GB (operator, layer, sanitizer, 48-layer numerical replay) and NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (full-model `Qwen/Qwen3-30B-A3B-FP8` `vLLM 0.35.0` serving).
  - **Build target**: AOT `compute_120f/sm_120f` (`CUDA Toolkit ≥ 13.1`, `--use_fast_math` OFF; or `-DHYPERGEMM_CUDA_ARCHS=120a` on CUDA 13.0). `SM121` is buildable via `120f`/`121a` but **untested on silicon**.
  - **Zero `libtorch` core**: Pure C++17/CUDA static library `libhypergemm.a`, thin C++20 `TORCH_LIBRARY(hypergemm)` extension, `0 B` spill stores/loads across all kernels, zero runtime JIT, zero hot-path `cudaStreamSynchronize` / `cudaMemcpyDtoH`.
- **Headline Measured Results** *(strictly separated by hardware and measurement level)*:
  - **Operator GEMM (`RTX 5060 Ti`, Cold L2)**: Dense `fp8_gemm_nt` reaches **`165.5 TF`** (`4096³`, **`1.73×`** vs `FlashInfer CUTLASS` exact FP32); Ragged Grouped GEMM reaches **`146.4–154.9 TF`** (**`1.62×–1.81×`** vs `Triton` FP32).
  - **Layer Fused MoE (`RTX 5060 Ti`, Cold L2, unified benchmark)**: `fused_moe_fp8` (`fp32_det`) achieves **`1.29×–2.40×`** over `FlashInfer sm12x_dsfp8` (exact FP32) on prefill (`Qwen3-30B/235B`, `DSV3-EP8`, `Mixtral-8x7B`); decode `T=1` trails (`0.902×`), `T=16` matches (`0.999×`).
  - **Online Serving (`RTX PRO 6000 96 GB`, `TP=1`, `vLLM 0.35.0`, `Qwen3-30B-A3B-FP8`)**: At `c=16` (`in=1024/4096/8192, out=128`), output throughput exceeds unpatched native `vLLM` (`DeepGemmExperts`, lossy `UE8M0`) by **`+19.56% / +11.79% / +7.00%`** across all 6 round-by-round comparisons. **Disclosed regressions**: `c=1` output throughput trails native by **`-0.36%` to `-1.80%`** and untuned `Triton` by **`-7.89%` to `-12.65%`**; `c=16, in=4096` TTFT p50 regresses **`+29.53%`** vs native; M7 strict Greedy (`0/4`) and Teacher-Forcing parity failed against default `UE8M0=1` baselines.
  - **Original Numerical Contract (`RTX 5060 Ti`, real 48-layer `Qwen3-30B-A3B-FP8`)**: **`48/48` layers and `384/384` sequences PASS** unmodified [`tests/ref.py`](tests/ref.py) (`rel_l2 ≤ 0.005`, `cos ≥ 0.9999`, worst layer `0.002332`).

### Quick Install

**Prerequisites**: Linux x86_64, `CUDA Toolkit ≥ 13.1` (`13.0` with `HYPERGEMM_CUDA_ARCHS=120a`), `CMake ≥ 3.26`, `Ninja`, C++20 host compiler, Python `≥ 3.10`, and `PyTorch ≥ 2.6` already installed in the active environment.

```bash
# 1. Fetch pinned CUTLASS 4.x leaf headers (sparse checkout of include/ only)
bash scripts/fetch_cutlass.sh

# 2. Build & install against your active PyTorch ABI (--no-build-isolation is required;
#    set HYPERGEMM_BUILD_TESTS=ON to compile the legacy QMMA reference kernel for pytest)
HYPERGEMM_BUILD_TESTS=ON pip install --no-build-isolation --no-deps -e .

# 3. Run the default test suite (requires no vLLM, FlashInfer, safetensors, or model weights)
HYPERGEMM_EXPECT_ALL_SCHEDULERS=0 pytest tests/ -m "not vllm and not snapshot" -q
```

---

## Motivation & Engineering Contribution

On consumer/workstation Blackwell (`SM120`), existing exact FP32-scale DeepSeek Block FP8 libraries (`CUTLASS 4.x`, `FlashInfer SM12xFp8`, `Triton`, `Humming`) run on half-rate legacy `QMMA.16832.F32` (`105.1 TF` microbenchmark ceiling on RTX 5060 Ti), whereas `DeepGEMM nv_dev` runs full-rate `QMMA.SF` (`205.0 TF`) but rejects exact FP32 scales and requires lossy power-of-two `UE8M0` scale conversion.

HyperGEMM's core engineering contribution is integrating and evaluating an end-to-end exact-FP32-scale SM120 stack:
- **Block-scaled MMA with exact FP32 block scales**: Pairs full-rate `QMMA.SF.16832.F32.E4M3.E4M3.E8` with unity `UE8M0` (`0x7F = 1.0`, prior art in [`vllm-project/humming`](https://github.com/vllm-project/humming)) and exact FP32 scale promotion every `K = 128` — preserving checkpoint FP32 scales without weight requantization or `UE8M0` rounding. *(Preserving FP32 block scales does **not** mean all internal arithmetic is FP32: MMA operands are FP8 E4M3 and inter-stage/final outputs use BF16 where specified.)* On RTX 5060 Ti, this achieves empirical `0-ULP` bitwise equality against legacy `QMMA.16832.F32` (not PTX-guaranteed on untested silicon).
- **Fused FC1 dual-projection + SwiGLU + FP8 requantization**: Trades off register pressure, shared memory, and weight re-reads across two tile shapes (`BM=16` decode vs `BM=128` prefill) without writing an intermediate BF16 FC1 tensor to DRAM.
- **FC2 reduction & adapters**: Deterministic FP32 top-k reduction (`fp32_det`, default) plus opt-in `fp32_atomic` / `bf16_atomic`, zero-padding ragged & masked Grouped GEMMs, and thin `vLLM 0.35.0` / `FlashInfer 0.7.8` adapters.
- **Scheduler discipline**: The default Grouped GEMM scheduler is static **`S0`**. Heterogeneous scheduler **`S3`** (`hetero_l2`) is an ablation-only option (`-DHYPERGEMM_ENABLE_ALL_SCHEDULERS=ON`); online serving results come from default `S0` and must **not** be attributed to `S3`.

---

## Core Operators & Quickstart

| Operator | Signature / Purpose |
|---|---|
| `hypergemm.fp8_gemm_nt` | Dense Block-FP8 NT GEMM (`BF16`/`FP32` output, zero-copy `MK`/`KM`/strided `a_scale`, `NK`/`KN` `b_scale`) |
| `hypergemm.fp8_grouped_gemm_nt_contiguous` | Ragged contiguous Grouped GEMM (zero `M`-padding, zero runtime TMA tensormap updates, CUDA Graph safe) |
| `hypergemm.fp8_grouped_gemm_nt_masked` | Masked `[E, max_M, K]` Grouped GEMM for EP low-latency CUDA Graph decode |
| `hypergemm.fused_moe_fp8` | End-to-end Fused MoE (`BF16` or pre-quantized `FP8` input, `gate_up` & `up_gate` layouts, EP `local_expert_offset`, `do_finalize=True/False`, `fp32_det` default) |

```python
import torch
import hypergemm

# 1. Dense Block-FP8 GEMM (a: [M, K] e4m3fn, b: [N, K] e4m3fn, FP32 block scales)
M, N, K = 256, 256, 256
a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
b = torch.randn((N, K), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
a_scale = torch.ones((M, K // 128), device="cuda", dtype=torch.float32)
b_scale = torch.ones((N // 128, K // 128), device="cuda", dtype=torch.float32)
out = hypergemm.fp8_gemm_nt(a, b, a_scale, b_scale, out_dtype=torch.bfloat16)

# 2. End-to-End Fused MoE (default: strict deterministic FP32 reduction `fp32_det`)
T, H, I, E, top_k = 16, 256, 128, 8, 2
hidden_states = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)
w1 = torch.randn((E, 2 * I, H), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
w2 = torch.randn((E, H, I), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
w1_scale = torch.ones((E, (2 * I) // 128, H // 128), device="cuda", dtype=torch.float32)
w2_scale = torch.ones((E, H // 128, I // 128), device="cuda", dtype=torch.float32)
topk_ids = torch.randint(0, E, (T, top_k), device="cuda", dtype=torch.int32)
topk_weights = torch.full((T, top_k), 1.0 / top_k, device="cuda", dtype=torch.float32)

y = hypergemm.fused_moe_fp8(
    hidden_states,
    w1, w2,
    w1_scale, w2_scale,
    topk_ids,
    topk_weights,
    w1_order="gate_up",  # or "up_gate" for FlashInfer layout
)
```

---

## Experimental Results (Separated by Hardware, Layer & Path)

Cloud serving latency/throughput (`RTX PRO 6000 Blackwell`) and local 48-layer accuracy diagnostics (`RTX 5060 Ti`, fixed FP32 non-MoE path) come from **different GPUs and execution paths**. Never extrapolate operator-level GEMM speedups directly to full-model token throughput, and never treat local streaming replay as a live cloud vLLM parity proof.

### 1. Local Operator & Layer Benchmarks (`RTX 5060 Ti 16 GB`, SM120)

Measured locally on NVIDIA GeForce RTX 5060 Ti (`36 SMs`, `32 MiB` L2, `101,376 B` opt-in SMEM, `426.1 GB/s` empirical DRAM BW, `180 W` TDP), **Cold L2 (`128 MiB` flush)**, `BF16` output, median (`p50`). Full tables, thermal/TDP notes, and ablations live in [`docs/experiments/summary.md`](docs/experiments/summary.md) and [`M6_RELEASE_VERIFICATION.md`](M6_RELEASE_VERIFICATION.md).

#### (a) Dense Block-FP8 GEMM (`fp8_gemm_nt`, GEMM-Only)
| Shape | HyperGEMM MK / KM | `FlashInfer CUTLASS` FP32 | Speedup vs FI FP32 | `DeepGEMM` (lossy UE8M0) |
|---|---:|---:|---:|---:|
| `4096³` | **`165.5 / 162.5 TF`** (`830.7 µs`) | `95.7 TF` (`1436.2 µs`) | **`1.73×`** | `167.8 TF` (`819.2 µs`) |
| `8192³` | **`162.0 / 160.6 TF`** (`6787.1 µs`) | `98.2 TF` (`11193.3 µs`) | **`1.65×`** | `166.7 TF` (`6594.6 µs`) |

*(M6 steady-state reproduction: `4096³ = 163.3 TF` / `1.71×`, `8192³ = 158.4 TF` / `1.65×`.)*

#### (b) Ragged Contiguous Grouped GEMM (`g1+g2`, GEMM-Only)
| Workload | HyperGEMM (`auto` / `static_128`) | `Triton` FP32 | vs `Triton` | `DeepGEMM` (lossy UE8M0) |
|---|---:|---:|---:|---:|
| `Qwen3-30B T=8192 unif` | **`146.4 / 143.9 TF`** (`4224.1 µs`) | `90.3 TF` | **`1.62×`** | `141.2 TF` (`4381.7 µs`) |
| `DSV3-EP8 T=8192 unif` | **`154.8 / 154.9 TF`** (`9316.4 µs`) | `89.3 TF` | **`1.73×`** | `161.3 TF` (`8947.7 µs`) |
| `Mixtral-8x7B T=1024 unif` | **`154.9 / 149.9 TF`** (`4659.2 µs`) | `85.8 TF` | **`1.81×`** | `142.4 TF` (`5067.8 µs`) |

*Beats lossy `DeepGEMM nv_dev` on `11/14` measured rows; `masked / contiguous` parity is `1.001×–1.048×`.*

#### (c) Layer-Level Fused MoE (`fused_moe_fp8`: `BF16` → Quant/Route → FC1+SwiGLU+Quant → FC2+Finalize → `BF16`)

*Unified interleaved benchmark ([`benchmarks/bench_moe_unified.py`](benchmarks/bench_moe_unified.py), `--rounds 3`, Cold L2 `128 MiB`, identical inputs/weights/routing/timing boundaries, `96/96` rows numerically verified):*

| Workload | Regime | HyperGEMM `fp32_det` (FP32) | `sm12x_dsfp8` (FP32) | Speedup vs `sm12x_dsfp8` (↑) | `cudnn_frost_mxfp8` (lossy UE8M0) |
|---|---|---:|---:|---:|---:|
| `Qwen3-30B T=4096 unif` | Prefill | **`2951.3 µs` (`104.8 TF`)** | `3816.1 µs` (`81.0 TF`) | **`1.29×`** | `3491.2 µs` (`88.6 TF`) |
| `Qwen3-30B T=8192 unif` | Prefill | **`5655.6 µs` (`109.4 TF`)** | `7647.2 µs` (`80.9 TF`) | **`1.35×`** | `6859.0 µs` (`90.2 TF`) |
| `Qwen3-235B T=4096 unif` | Prefill | **`10051.2 µs` (`123.1 TF`)** | `13945.0 µs` (`88.7 TF`) | **`1.39×`** | `11728.7 µs` (`105.5 TF`) |
| `DSV3-EP8 T=4096 unif` | Prefill | **`5851.3 µs` (`123.3 TF`)** | `9348.8 µs` (`77.2 TF`) | **`1.60×`** | `6817.5 µs` (`105.8 TF`) |
| `DSV3-EP8 T=8192 unif` | Prefill | **`11443.2 µs` (`126.1 TF`)*** | `17393.2 µs` (`83.0 TF`) | **`1.52×`** | `13197.0 µs` (`109.3 TF`) |
| `Mixtral-8x7B T=1024 unif` | Prefill | `5334.0 µs` (`135.3 TF`) | `12798.0 µs` (`56.4 TF`) | **`2.40×`** | **`5084.0 µs` (`141.9 TF`)** |
| `Qwen3-30B T=1` (CUDA Graph) | Decode | `124.9 µs` (`302.2 GB/s`) | **`112.6 µs`** | `0.902×` (`1.109×` lat.) | `118.8 µs` |
| `Qwen3-30B T=16` (CUDA Graph) | Decode | `1494.0 µs` (`404.3 GB/s`) | `1492.0 µs` | `0.999×` (`1.001×` lat.) | `1547.5 µs` |
| `Qwen3-235B T=1024` (eager) | Memory | **`6236.3 µs`** (`387.4 GB/s`) | `6351.9 µs` | **`1.019×`** | `6683.1 µs` |

*\* Opt-in `bf16_atomic` reaches `11054.1 µs` (`130.5 TF`, `1.57×` vs `sm12x_dsfp8`). Full 24×4 table in [`M6_RELEASE_VERIFICATION.md`](M6_RELEASE_VERIFICATION.md).*

---

### 2. M7 Cloud End-to-End Serving (`1× RTX PRO 6000 Blackwell Workstation Edition 96 GB`, `TP=1`, `vLLM 0.35.0`)

Measured on `Qwen/Qwen3-30B-A3B-FP8` (`d206ba732169f29bb77fbf80fc2c4b81d4d30782`), `out=128`, 2 balanced interleaved rounds (`A→C→B`, `B→C→A`; `32` req/round at `c=1`, `64` req/round at `c=16`, `0` failed requests). Full 36-run raw data and 48-layer `nsys` breakdown live in [`M7_E2E_REPORT.md`](M7_E2E_REPORT.md).

#### (a) Serving Throughput & Latency (2-Round Medians — Including Regressions)
| Workload (`conc`, `in`, `out=128`) | Group A (`Unpatched Native Auto`: `DeepGemmExperts`, UE8M0) | Group B (`Forced Triton`, untuned default config†) | Group C (`HyperGEMM fp32_det`, exact FP32) | C vs A | C vs B |
|---|---:|---:|---:|---:|---:|
| **`c=16, in=1024`** Out TP (tok/s) / TTFT p50 (ms) | `983.85` / `230.25` | `1139.28` / `233.76` | **`1176.26`** / **`199.10`** | **`+19.56%`** / `-13.53%` | `+3.25%`‡ / `-14.83%` |
| **`c=16, in=4096`** Out TP (tok/s) / TTFT p50 (ms) | `575.01` / **`583.56`** | `624.06` / `760.29` | **`642.81`** / `755.89` | **`+11.79%`** / **`+29.53%`** (reg.) | `+3.01%` / `-0.58%` |
| **`c=16, in=8192`** Out TP (tok/s) / TTFT p50 (ms) | `316.93` / `1273.83` | `324.77` / `1342.57` | **`339.11`** / **`1267.27`** | **`+7.00%`** / `-0.51%` | `+4.41%` / `-5.61%` |
| **`c=1, in=1024`** Out TP (tok/s) / TPOT p50 (ms) | `186.30` / `5.048` | **`212.51`** / **`4.455`** | `185.62` / `5.148` | **`-0.36%`** / `+1.99%` | **`-12.65%`** / `+15.57%` |
| **`c=1, in=4096`** Out TP (tok/s) / TPOT p50 (ms) | `166.92` / `5.218` | **`184.78`** / **`4.620`** | `163.92` / `5.316` | **`-1.80%`** / `+1.87%` | **`-11.29%`** / `+15.05%` |
| **`c=1, in=8192`** Out TP (tok/s) / TPOT p50 (ms) | `136.96` / `5.466` | **`146.93`** / **`4.869`** | `135.34` / `5.558` | **`-1.18%`** / `+1.67%` | **`-7.89%`** / `+14.15%` |

- At `c=16`, `C` leads unpatched native `A` in output throughput across **all 6 round-by-round comparisons** (`+19.56% / +11.79% / +7.00%` medians).
- **Explicit regressions & caveats**:
  - At `c=1`, `C` trails `A` by **`-0.36%` to `-1.80%`** and trails `B` by **`-7.89%` to `-12.65%`** (`TPOT +14.15%` to `+15.57%`).
  - At `c=16, in=4096`, `C` TTFT p50 regressed **`+29.53%`** vs `A` (`755.89 vs 583.56 ms`).
  - † `vLLM 0.35.0` shipped no tuned RTX PRO 6000 Triton MoE config, so Group `B` ran default Triton parameters; ‡ in `1/6` `c=16` round comparisons (`c=16, in=1024` R2), `B` (`1148.54 tok/s`) beat `C` (`1135.70 tok/s`). GPU clocks/power were not locked on the cloud host.

#### (b) M7 Strict Cloud Quality Checks (Original Failures Preserved Verbatim)
- **Strict Greedy & Teacher-Forcing Parity** (`4` prompts, `576` tokens, unmodified thresholds `mean ≤ 0.05, p95 ≤ 0.15, max ≤ 0.50`):
  - `C_fp32_det vs A_native_auto`: **FAIL** (`Greedy 0/4`, mean prefix `0.086`; TF `mean=0.0697, p95=0.2680, max=6.4126`).
  - `C_fp32_det vs B_triton`: **FAIL** (`Greedy 0/4`, mean prefix `0.080`; TF `mean=0.0746, p95=0.3034, max=3.2814`).
  - `C_bf16_atomic vs B_triton`: **FAIL** (`Greedy 0/4`, mean prefix `0.105`; TF `mean=0.0687, p95=0.3139, max=3.0542`).
- **WikiText-2 Perplexity** (`lm_eval`, `limit=64`, `62` effective segments, `stderr=N/A`): `A = 11.1969`, `B = 11.1730`, `C_bf16_atomic = 11.1680`, `C_fp32_det = 11.1595` (passes the `≤ 1.5%` no-catastrophic-degradation gate; **not** claimed as statistically significant quality improvement).

---

### 3. M8 Local Offline 48-Layer Numerical Diagnostics (`RTX 5060 Ti 16 GB`)

To investigate the M7 `pos=1` divergence (`6.41 / 3.28` nats) locally without renting another cloud GPU, M8 streamed all 48 layers + `model.norm` + `lm_head` of `Qwen/Qwen3-30B-A3B-FP8` with an identical FP32 non-MoE path across MoE backends (full reports: [`M8_1_NUMERICAL_RCA_REPORT.md`](M8_1_NUMERICAL_RCA_REPORT.md), [`M8_2_FULL_DEPTH_VALIDATION_REPORT.md`](M8_2_FULL_DEPTH_VALIDATION_REPORT.md)):

- **Original Design Accuracy Contract ([`tests/ref.py`](tests/ref.py) `ref_fused_moe_fp32`, `rel_l2 ≤ 0.005` & `cos ≥ 0.9999`)**:
  - Replayed across **all `48/48` layers and `384/384` individual sequences** (`1,160` tokens/layer, real checkpoint weights) via [`scripts/m8_2_validation/check_hypergemm_m8.py`](scripts/m8_2_validation/check_hypergemm_m8.py) and archived in [`docs/experiments/m8_2_validation/original_ref_contract_48layers.jsonl`](docs/experiments/m8_2_validation/original_ref_contract_48layers.jsonl): **`48/48` layers & `384/384` sequences PASS** (`rel_l2` range `0.001464–0.002332`, mean `0.002224`, worst layer `L33 = 0.002332`, min `cos = 0.99999728`; worst single sequence `L03 B_seq1 = 0.002937`).
  - HyperGEMM's on-device BF16 dynamic quantizer matched `tests/ref.py::quant_fp8_1x128` with **`max_abs = 0.0` across all `48/48` layers**; same-process `HyperGemmFusedMoEExperts` (real `vLLM` adapter) vs direct `hypergemm.fused_moe_fp8` was **`bitwise_equal = True` (`max_abs = 0.0`)** on `L0, L4, L29` ([`adapter_vs_direct_L0_L4_L29.json`](docs/experiments/m8_2_validation/adapter_vs_direct_L0_L4_L29.json)).
- **48-Layer Natural-Routing Comparison vs Unquantized-Activation `Ref_HighPrec`** (`A` and `B` continuation sets, `576` scored positions each, shared prompt prefixes):

| Implementation (Local Streaming 48L, Natural Routing) | A-set Mean KL | B-set Mean KL | A-set Top-1 | B-set Top-1 |
|---|---:|---:|---:|---:|
| **`HyperGEMM fp32_det`** (exact FP32 scales) | **`0.003397`** | `0.004392` | **`97.92%`** | **`97.40%`** |
| **`Triton E8M0=OFF`** (exact FP32 scales) | `0.003680` | **`0.004048`** | `97.74%` | `97.05%` |
| `Triton E8M0=ON` (SM120 default lossy UE8M0) | `0.014703` | `0.014744` | `95.49%` | `95.66%` |
| `DeepGEMM E8M0=ON` (SM120 default lossy UE8M0) | `0.019050` | `0.021896` | `96.53%` | `96.53%` |

- **Interpretation Boundary**: `HyperGEMM fp32_det` achieves substantially lower KL than both `UE8M0=ON` backends across both sets (tracing the M7 `pos=1` `6.41 / 3.28` nat divergence to SM120 default `UE8M0` `ceil` rounding on the `pos=0` outlier activation, consistent with L46–L47 cancellation). Against `Triton E8M0=OFF`, each leads KL on one set (`A` Top-1 differs by `1/576` token); this sample size does **not** justify claiming overall model-quality improvement or interpreting KL ratios as accuracy multiples. Because local streaming uses a different non-MoE path than cloud vLLM (same-backend `local_C` vs `cloud_C` on A-set differs by `mean=0.05073, p95=0.22997`), local 48-layer replay **does not replace** a live cloud `vLLM (Triton + E8M0=0)` parity test.

---

## Known Limitations & Negative Results

1. **No Live Cloud `vLLM (Triton + E8M0=0)` Parity Re-Run**: M7 cloud strict Greedy (`0/4`) and Teacher-Forcing checks failed against SM120's default `UE8M0=1` baselines (`A`, `B`). M8.2 local 48-layer replay explains the mechanism, but live full-vLLM cloud parity with `VLLM_USE_DEEP_GEMM_E8M0=0` has not been executed.
2. **Low-Concurrency & Specific Prefill TTFT Regressions**: On RTX PRO 6000 (`Qwen3-30B-A3B-FP8`), `c=1` decode trails both unpatched native `A` (`-0.36%` to `-1.80%`) and untuned `Triton B` (`-7.89%` to `-12.65%`); `c=16, in=4096` TTFT p50 regressed `+29.53%` vs `A`. Locally on RTX 5060 Ti, single-layer `Qwen3-30B T=1` decode trails `sm12x_dsfp8` (`0.902×`).
3. **Nsight Compute (`ncu`) Hardware Counters Restricted**: Both local RTX 5060 Ti and cloud RTX PRO 6000 hosts enforced `RmProfilingAdminOnly=1` (`ncu` exit `3`). Performance analysis relies on microbenchmarks, `nsys` kernel timings, and static `ptxas` register/SMEM stats rather than `ncu` hardware counters.
4. **M6 `racecheck` Waiver Pending Independent Cross-Check**: Compute Sanitizer `memcheck` and `synccheck` passed with `0` errors; `racecheck` passed with `0` errors under `--racecheck-memcpy-async no`, backed by a standalone SM120 minimal reproducer ([`scripts/repro_sm120_racecheck.cu`](scripts/repro_sm120_racecheck.cu)), pending cross-check on a newer sanitizer release.
5. **Opt-In Paths, Alignment & Silicon Scope**:
   - `bf16_atomic` remains opt-in (`fp32_det` is default).
   - `S3` heterogeneous scheduler is ablation-only (`S0` is default).
   - Strict block alignment (`K % 128 == 0`, `N % 128 == 0`, `H % 128 == 0`, `I % 128 == 0`); unaligned shapes raise explicit errors without silent fallback.
   - `0-ULP` unity-scale `QMMA.SF(0x7F)` parity is empirically verified on RTX 5060 Ti (`SM120`), not guaranteed on untested silicon (`SM121`).

---

## Build Options, Testing & Reproducibility

### CMake / Wheel Builds

```bash
# Direct CMake build (also produces standalone C++17 static library build/libhypergemm.a)
cmake -B build -G Ninja -DHYPERGEMM_BUILD_TESTS=ON
cmake --build build

# Build all M3 ablation schedulers (ramp_rt, two_bucket, hetero_l2)
HYPERGEMM_BUILD_TESTS=ON HYPERGEMM_ENABLE_ALL_SCHEDULERS=ON \
  pip install --no-build-isolation --no-deps -e .

# Build a non-editable wheel
pip wheel --no-build-isolation --no-deps --wheel-dir dist .
```

### Pytest Markers & Optional Dependencies

Default `pytest tests/` collects cleanly even when optional packages (`vllm`, `safetensors`, `flashinfer`) are absent; optional tests skip automatically via `pytest.importorskip` or environment checks. Registered markers in [`pyproject.toml`](pyproject.toml):

- `archive` — Offline verification tests against archived M8 JSON artifacts (no GPU or `vLLM` required).
- `vllm` — Live `vLLM` + CUDA integration probes (requires `vllm`).
- `snapshot` — Real checkpoint tests (requires `HYPERGEMM_QWEN3_SNAPSHOT_DIR` pointing to `Qwen/Qwen3-30B-A3B-FP8` @ `d206ba732169f29bb77fbf80fc2c4b81d4d30782`).

### Reproducing M8 Offline Archive Audit & Original Contract Replay

```bash
# Offline audit of archived 48-layer M8 JSONs (stdlib only, no GPU required)
python scripts/m8_2_validation/check_hypergemm_m8.py --repo .

# Optional GPU replay against unmodified tests/ref.py (requires pinned Qwen3 snapshot + Pass 1 cache)
python scripts/m8_2_validation/check_hypergemm_m8.py --repo . --gpu \
  --cache /path/to/ref_canonical_L48 \
  --snapshot /path/to/Qwen3-30B-A3B-FP8-snapshot \
  --layers 0,4,29 --output /tmp/m8_replay.jsonl
```

### M7 / M8 Provenance Notes
- **M7 quality prompts (`prompts_quality.json`)**: Deterministically generated by [`benchmarks/e2e_vllm_qwen3.sh`](benchmarks/e2e_vllm_qwen3.sh) (lines 88–103; SHA-256 `70bc748d6b690cb1593f13154a9e04134823185ec24b92914be32dee44235760`).
- **External M7 cloud artifacts**: Cloud continuation JSONs `tf_A_native_auto.json` (`0f8c3cab6f3e79efff8620488bd46544c7f72c139952a31acb1d2185bcda6eaa`), `tf_B_triton.json` (`4d02c8ca797c14735dd38c375d1b9b7d8d8f2fda3db3a6d43c6837affdf5b9f3`), and the cloud-only Stage 5b 48-layer `nsys` helper `profile_fullmodel_nsys.py` are archived in the external M7 evidence bundle (not bundled here). To re-run M8.2 scripts, set `HYPERGEMM_QWEN3_SNAPSHOT_DIR` and `HYPERGEMM_M7_QUALITY_DIR`.

---

## Repository Layout

```text
.
├── csrc/                    # Pure C++17/CUDA SM120 kernels, runtime & TORCH_LIBRARY bindings
│   ├── include/hypergemm/   # Public C++ headers (types.h, hypergemm.h)
│   ├── kernels/             # Dense, Grouped, Fused MoE, tile planner, PTX/swizzle/scheduler
│   ├── runtime/             # Cached device props, workspace sizing, TMA helpers
│   └── bindings/            # C++20 PyTorch TORCH_LIBRARY(hypergemm) extension
├── python/hypergemm/        # Python API & thin vLLM / FlashInfer adapters
├── patches/                 # Minimal vLLM 0.35.0 backend registration patch
├── tests/                   # Accuracy (0-ULP & tests/ref.py), edge cases, CUDA Graph & M8 tests
├── benchmarks/              # Dense, Grouped, unified MoE, E2E vLLM & NCU scripts
├── scripts/                 # fetch_cutlass.sh, cloud_deploy.sh, sanitizer & M8 replay scripts
└── docs/                    # Architecture, design spec & M1–M8 raw CSV/JSON artifacts
```

---

## Prior Art & Acknowledgments

HyperGEMM builds directly on established SM120 / Hopper techniques and does not claim them as original inventions (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)):
- **Unity-scale `QMMA.SF(0x7F)`**: Prior art in [`vllm-project/humming`](https://github.com/vllm-project/humming) (`mxmma.cuh:36`, `kSFOne = 0x7f`) and the SM120 community.
- **Warp-specialized `384`-thread (`40r/232r`) FP8 pipeline & `B128/B64` swizzle**: `DeepGEMM` (`nv_dev`, PR #324) and `CUTLASS 4.x`.
- **SM120 fused Block-FP8 MoE baseline**: `FlashInfer 0.7.8` `SM12xFp8`.
- **Scheduler ablation baselines**: `RaMP` (`arXiv:2604.26039v2`) for `S1`, bucketed dispatch (`lxe/inference-optimization`) for `S2`, and related work in `SonicMoE`, `Stream-K`, `MegaBlocks`, and `ScatterMoE`.
- **Real routing traces**: `InternScience/Sage-A1.5` (Apache-2.0, `carlosfelipe/moe-anywhere-routing-traces`).

---

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — Microarchitecture, SM120 register/SMEM math, synchronization, M3 scheduler findings, and negative-result log.
- [`docs/experiments/summary.md`](docs/experiments/summary.md) — Consolidated verified benchmarks and reproduction commands (M1–M4).
- [`M6_RELEASE_VERIFICATION.md`](M6_RELEASE_VERIFICATION.md) — M6 Release Candidate verification (wheel, sanitizers, real `vLLM 0.35.0` proof, unified 24×4 MoE comparison).
- [`M6_1_PRECLOUD_REPORT.md`](M6_1_PRECLOUD_REPORT.md) — M6.1 Pre-Cloud Readiness (unpatched-A / B / C real `Qwen3-30B-A3B` single-layer `vLLM 0.35.0` & `nsys` proof, strengthened SM120 racecheck reproducer).
- [`M7_E2E_REPORT.md`](M7_E2E_REPORT.md) — M7 Cloud End-to-End serving, 48-layer `nsys` kernel breakdown, and quality report (`RTX PRO 6000 Blackwell 96 GB`, all 36 serving runs & strict Greedy/TF failures retained).
- [`M8_1_NUMERICAL_RCA_REPORT.md`](M8_1_NUMERICAL_RCA_REPORT.md) — M8.1 Numerical RCA (single/multi-layer isolation, permutation/CUDA Graph checks, UE8M0 vs FP32 investigation).
- [`M8_2_FULL_DEPTH_VALIDATION_REPORT.md`](M8_2_FULL_DEPTH_VALIDATION_REPORT.md) — M8.2 Full 48-layer streaming validation + original `tests/ref.py` contract replay (`48/48` layers & `384/384` sequences PASS, same-process adapter bitwise check, UE8M0 `ceil` & BF16 rounding audit).
- [`CLOUD_RUNBOOK.md`](CLOUD_RUNBOOK.md) — Copy-pasteable cloud verification runbook (two-venv deployment, phased resumable A/C/B + `bf16_atomic` serving & quality suite).
- [`docs/superpowers/specs/2026-12-17-hypergemm-sm120-fp8-design.md`](docs/superpowers/specs/2026-12-17-hypergemm-sm120-fp8-design.md) — Approved Design Spec v1.2.

## License

Apache License, Version 2.0 — see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
