# Third-Party Notices & Provenance Audit

HyperGEMM itself is licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).
No third-party source code is vendored inside this Git repository. Below is the complete audit of external build-time headers, framework integration targets, benchmark baselines, prior-art references, and evaluation datasets referenced by HyperGEMM.

## 1. Build-Time External Header Dependency (Fetched via `scripts/fetch_cutlass.sh`)

| Component | Source Repository | Pinned Commit / Version | License | Usage in HyperGEMM |
|---|---|---|---|---|
| **NVIDIA CUTLASS** | `https://github.com/NVIDIA/cutlass` | `39443ce4b67b` | **BSD-3-Clause** | Optional non-SM120 fallback only: `csrc/kernels/ptx_sm120.cuh` includes `<cutlass/arch/reg_reconfig.h>` (`cutlass::arch::warpgroup_reg_alloc` / `warpgroup_reg_dealloc`) under `#else` when `__CUDA_ARCH__ < 1200`. On SM120 (`__CUDA_ARCH__ >= 1200`), inline PTX `setmaxnreg` is emitted directly. |

## 2. Optional Runtime Framework Integration Targets (Not Bundled)

| Component | Source Repository | Tested Version / Commit | License | Usage |
|---|---|---|---|---|
| **PyTorch** | `https://github.com/pytorch/pytorch` | `2.15.0+cu132` (dev), `2.14.x` (vLLM env) | **BSD-3-Clause** | `TORCH_LIBRARY` C++ extension (`_C.so`). Core C++/CUDA static library `libhypergemm.a` has **zero** `libtorch` symbols. |
| **FlashInfer** | `https://github.com/flashinfer-ai/flashinfer` | `0.7.8` (`78157a9d6116`) | **Apache-2.0** | Optional adapter `python/hypergemm/adapters/flashinfer.py` subclasses `MoERunner`; also used as benchmark baseline (`sm12x_dsfp8`, `cudnn_frost_mxfp8`, `cutlass`). |
| **vLLM** | `https://github.com/vllm-project/vllm` | `0.35.0` / `8d681637ea60` | **Apache-2.0** | Optional adapter `python/hypergemm/adapters/vllm.py` (`FusedMoEExpertsModular`) and minimal registration diff `patches/vllm_register.diff`. |

## 3. Prior-Art & Benchmark Reference Projects (Not Bundled)

| Project | Source / Reference | License | Attribution |
|---|---|---|---|
| **Humming** | `https://github.com/vllm-project/humming` (`mxmma.cuh:36`, `kSFOne = 0x7f`) | **Apache-2.0** | Prior art for full-rate SM120 `QMMA.SF` with unity `0x7F` UE8M0 scale; explicitly credited in `README.md`, `csrc/kernels/ptx_sm120.cuh`, and `docs/architecture.md`. |
| **DeepGEMM** | `https://github.com/deepseek-ai/DeepGEMM` (`nv_dev` `7292e7bd0ef3`, PR #324) | **MIT** | Prior art for SM120 `384`-thread (`40r/232r`) warp specialization & `B128/B64` TMA swizzle; benchmarked as a lossy UE8M0 reference baseline only. |
| **Triton** | `https://github.com/triton-lang/triton` (`3.9.0`) | **MIT** | Benchmark baseline (`triton_fp8_bw`). |
| **Sage-A1.5 Routing Traces** | `https://huggingface.co/datasets/carlosfelipe/moe-anywhere-routing-traces` (`InternScience/Sage-A1.5`) | **Apache-2.0** | Real 40-layer `E=256, k=8` routing trace (`real_trace_e3.tsv`, not committed to Git) used in M3 scheduler ablations. |
| **Qwen3-30B-A3B-FP8 Config / Weights** | `https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8` | **Apache-2.0** | Official `config.json` archived in `docs/experiments/prespec/qwen3_30b_fp8_config.json`; model weight tensors are **never** committed to this repository. |
