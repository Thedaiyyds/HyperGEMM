# HyperGEMM M7 Cloud End-to-End Experimental Report (`Qwen/Qwen3-30B-A3B-FP8` on RTX PRO 6000 Blackwell)

> **Epistemic Discipline Notice**: Throughout this report, every claim is explicitly tagged by evidence tier:
> - **[Measured Fact]**: Directly recorded from hardware telemetry (`nvidia-smi`, CUPTI `TARGET_INFO_GPU` / `CUPTI_ACTIVITY_KIND_KERNEL`), JSON benchmark outputs, or unmodified verification logs.
> - **[Source-Verified Deduction]**: Exact mathematical or control-flow consequence derived directly from frozen source code (`08ac740`) combined with measured parameters.
> - **[Unverified Hypothesis]**: Plausible mechanism not directly isolated by M7 instrumentation (e.g., due to host NCU counter lockout, absence of live-serving `nsys` traces, or absence of an unquantized BF16/FP32 full-model reference).
>
> All failing checks and non-winning performance scenarios are preserved verbatim without post-hoc threshold modification. No CUDA kernel in `csrc/` was modified during or after M7.

---

## 1. Experimental Provenance & Environment

### 1.1 Hardware Telemetry **[Measured Fact]**

Hardware parameters were collected directly from `nvidia-smi` during Stage 1 deployment (`deploy.log`) and CUPTI `TARGET_INFO_GPU` inside the Stage 5 `nsys` capture (`nsys_fullmodel_C_hypergemm.2.sqlite`):

| Field | Measured Value | Source |
|---|---|---|
| GPU Model | `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`GB202`, rev `161`) | `nvidia-smi` + CUPTI `TARGET_INFO_GPU` |
| Compute Capability | `12.0` (`SM120`, `smMajor=10, smMinor=4`) | `nvidia-smi` + CUPTI |
| Streaming Multiprocessors (`smCount`) | **`188`** | CUPTI `TARGET_INFO_GPU` |
| L2 Cache (`l2CacheSize`) | `134,217,728 B` (`128 MiB`) | CUPTI `TARGET_INFO_GPU` |
| Total VRAM | `97,887 MiB` (`101,973,491,712 B` usable) | `nvidia-smi` + CUPTI |
| Nominal Boost Clock / Mem BW (reported by driver) | `2617 MHz` / `1792.128 GB/s` | CUPTI `TARGET_INFO_GPU` |
| Power Limit | `550.00 W` | `nvidia-smi` |
| Shared Memory / SM (`maxShmemPerSm` / opt-in max) | `102,400 B` / `101,376 B` | CUPTI `TARGET_INFO_GPU` |
| Registers / SM (`maxRegistersPerSm`) | `65,536` (`maxWarpsPerSm=48`, `maxBlocksPerSm=24`) | CUPTI `TARGET_INFO_GPU` |
| Topology | Single GPU, `TP=1` | `e2e_vllm_qwen3.sh` |

### 1.2 Software Stack, Model & Code Versions **[Measured Fact]**

| Component | Exact Version / Identifier | Source |
|---|---|---|
| HyperGEMM Source Archive | Git commit `08ac740` (branch `rc/m6.1-pre-cloud`; `csrc/` frozen since `3e10684`, 0 diff) | Local `git archive` + SHA-256 verified on cloud |
| Wheel Build | Non-editable wheel `hypergemm==0.1.0.dev0` compiled with `HYPERGEMM_CUDA_ARCHS=120f` | `deploy_env.json` |
| OS / Python | Ubuntu 24.04.3 LTS, Python `3.12` (isolated `venv_native` and `venv_hypergemm`) | `deploy.log` |
| NVIDIA Driver / NVCC | Driver `595.91.07` / `nvcc` CUDA `13.1.115` (`V13.1.115`) | `deploy.log` |
| PyTorch | `2.14.0+cu130` (CUDA runtime `13.0`) | `deploy_env.json` |
| vLLM | `0.35.0` (V1 engine; `venv_native` 100% unpatched, `venv_hypergemm` patched with HyperGEMM oracle/CLI hook only) | `deploy_env.json`, `quality_meta_*.json` |
| FlashInfer | `0.7.6.post1` (note: precompiled kernels warning in vLLM logs; attention used FlashAttention v2) | `stage0_smoke.log`, `quality_meta_*.json` |
| Nsight Systems / Compute | `nsys 2025.4.1.0` / `ncu` present (`ncu --probe` exit `3`, blocked by host `RmProfilingAdminOnly=1`) | `stage567.log`, `ncu/stage6_status.json` |
| Model & Pinned HF Revision | `Qwen/Qwen3-30B-A3B-FP8` @ `d206ba732169f29bb77fbf80fc2c4b81d4d30782` (`48` layers, `E=128`, `top_k=8`, `H=2048`, `I=768`, Block-FP8 `128x128`) | `model_snapshot.json` |
| Cloud Run ID & Wall-Clock | `RUN_ID=m7_rtxpro6000_20261221`; Stages 1–7 elapsed ~53 min (`08:18Z–09:11Z`); total incl. deploy + Stage 0 ~78 min | `checkpoints/*.done`, logs |

### 1.3 Cloud Temporary Fixes & Execution Scripts (Zero Repo Source Edits) **[Measured Fact]**

No file inside the unpacked `HyperGEMM` repository (`08ac740`) was modified on the cloud instance. Three operational wrappers/fixes were executed outside the repository tree:
1. **System header fix during deployment**: The base Ubuntu 24.04 container lacked `Python.h`; installed `python3.12-dev` via `apt-get install -y --no-install-recommends python3.12-dev`, then re-ran `scripts/cloud_deploy.sh` cleanly.
2. **Detached stage wrappers**: To prevent transient SSH proxy drops (`kex_exchange_identification`) from interrupting GPU runs, `benchmarks/e2e_vllm_qwen3.sh` was invoked via `nohup` wrappers (`run_stages123.sh`, `run_stage4.sh`, `run_stages567.sh`) using identical `RUN_ID=m7_rtxpro6000_20261221` and `SERVE_PROMPTS_C1=32`, `SERVE_PROMPTS_C16=64`. Stages 1–3 exited with `rc=1` on strict Greedy/TF parity checks (recorded in `stage123_exit_codes.json`) and proceeded cleanly to Stage 4 after verifying zero runtime errors, zero NaNs, 100% TF coverage, and valid hit logs.
3. **Stage 5b full-model 48-layer `nsys` script (`profile_fullmodel_nsys.py`)**: Added alongside `stage5_trace_proof` (single-layer) to profile all 48 layers of `Qwen/Qwen3-30B-A3B-FP8` across Groups A, B, and C with `VLLM_ENABLE_V1_MULTIPROCESSING=0` and `nsys profile --trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=repeat:3`.

---

## 2. Verified Actual Execution Paths (Groups A / B / C / Optional `bf16_atomic`)

Every group's actual runtime backend was verified across three independent evidence channels: (1) vLLM startup layer table (`meta/server_backend_lines_*`), (2) HyperGEMM hit logs (`hits/*.jsonl`), and (3) Stage 5 `nsys` CUPTI demangled GPU kernel names (**[Measured Fact]**):

| Group | Python Env & CLI Flag | Registered MoE Class (48/48 layers) | Post-Load `w13` Scale Dtype (single-layer) | Actual GPU MoE Kernels Observed in `nsys` (48-layer) | HyperGEMM Hit Log Proof | Non-MoE Layers (All Groups Identical) |
|---|---|---|---|---|---|---|
| **A (`A_native_auto`)** | `venv_native` (unpatched vLLM 0.35.0), **omits `--moe-backend`** | `TritonOrDeepGemmExperts` (`fp8_backend=DEEPGEMM`) | `torch.int32` (lossy UE8M0 re-quantized; `is_deep_gemm_e8m0_used=True`) | **`deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl`** (`1536x2048` FC1 & `2048x768` FC2) + `_fwd_kernel_ep_scatter_2` + `_silu_mul_quant_fp8_packed_kernel` + `_fwd_kernel_ep_gather` across **all 3 profiled regimes** (Prefill-4096, Decode B=1, Decode B=16; did **not** switch to Triton at B=1/B=16) | 0 hits (verified `expect-zero-hits` PASS) | 96× `DeepGemmFp8BlockScaledMMKernel` (QKV/O), 50× unquantized BF16 (embed, 48× router gate, lm_head), FlashAttention v2 (`flash_fwd_splitkv_kernel`), Triton RMSNorm/RoPE |
| **B (`B_triton`)** | `venv_hypergemm`, `--moe-backend triton` | `TritonExperts` (`fp8_backend=TRITON`) | `torch.float32` | **`fused_moe_kernel`** + `per_token_group_quant_8bit_register_kernel` + `act_and_mul_kernel` + `moe_align_block_size_kernel` + `count_and_sort_expert_tokens_kernel` + `moe_sum_vec_kernel`. **Config warning**: vLLM logged `Using default MoE config... Config file not found` for `E=128,N=768,RTX_PRO_6000_Blackwell`. | 0 hits (verified `expect-zero-hits` PASS) | Same as Group A |
| **C (`C_hypergemm_fp32_det`)** | `venv_hypergemm`, `--moe-backend hypergemm`, `REDUCTION_MODE=fp32_det`, `DETERMINISTIC=1` | `HyperGemmFusedMoEExperts` (`fp8_backend=HYPERGEMM`) | `torch.float32` (exact checkpoint FP32 scales preserved) | Prefill-4096: `quant_1x128_bf16_kernel` + `route_{hist,prefix,scatter}` + **`fc1_b_swiglu_quant_kernel`** + **`fc2_grouped_finalize_kernel<128,128,128>`** + **`det_reduce_fp32_kernel`**. Decode B=1 / B=16: `quant_and_route_small_kernel` + **`fc1_swiglu_quant_kernel<16,128,64>`** + **`fc2_grouped_finalize_kernel<16,128,128>`** + **`det_reduce_fp32_kernel`**. | All stages PASS (`fp32_det`, `det=True`, `H=2048, I=768, E=128, top_k=8`); `trace_verify_C.json` PASS | Same as Group A |
| **Optional (`C_bf16_atomic`)** | `venv_hypergemm`, `--moe-backend hypergemm`, `REDUCTION_MODE=bf16_atomic`, `DETERMINISTIC=0` | `HyperGemmFusedMoEExperts` (`fp8_backend=HYPERGEMM`) | `torch.float32` | Stage 3 quality/PPL only (not run in Stage 4 serving or Stage 5 `nsys`). Uses `Fc2Mode::Bf16Atomic` (`red.add.bf16x2`). | Stage 3 hit logs PASS (`bf16_atomic`, `det=False`) | Same as Group A |

---

## 3. Stage 4 Fairness Audit & Serving Benchmark Results

### 3.1 Serving Configuration & Fairness Audit **[Measured Fact]**

All 36 Stage 4 serving JSONs (`serve_*_r[12].json`) and all 6 Stage 4 server startup logs (`server_*_r[12].log`) were programmatically audited:

| Parameter | Group A (`r1`, `r2`) | Group B (`r1`, `r2`) | Group C (`r1`, `r2`) | Parity Status |
|---|---|---|---|---|
| Model & HF Revision | `Qwen/Qwen3-30B-A3B-FP8 @ d206ba73...` | Identical | Identical | **EXACT MATCH** |
| `max_model_len` / `max_num_seqs` / `gpu_mem_util` | `9216` / `64` / `0.85` | Identical | Identical | **EXACT MATCH** |
| `enable_prefix_caching` / `enable_chunked_prefill` | `False` / `True` (`max_num_batched_tokens=8192`) | Identical | Identical | **EXACT MATCH** |
| `cudagraph_mode` / capture sizes | `FULL_AND_PIECEWISE` (`[1,2,4,8,16,...,128]`) | Identical | Identical | **EXACT MATCH** |
| Warmup before each server sweep | `4` random prompts (`in=256, out=32, c=2, seed=0`) | Identical | Identical | **EXACT MATCH** |
| Client benchmark args (`vllm bench serve`) | `dataset=random`, `out=128`, `ignore_eos=True`, `seed=0`, `request_rate=inf`, `burstiness=1.0` | Identical | Identical | **EXACT MATCH** |
| Completed / Failed (`c=1` / `c=16` per round) | `32/0` (`c=1`), `64/0` (`c=16`) | `32/0` (`c=1`), `64/0` (`c=16`) | `32/0` (`c=1`), `64/0` (`c=16`) | **EXACT MATCH (0 failed)** |
| Actual `total_input_tokens` / `total_output_tokens` | Exact `N * input_len` / `N * 128` across all 12 runs | Exact across all 12 runs | Exact across all 12 runs | **EXACT MATCH** |
| Interleaving Order | Round 1: `A → C → B`; Round 2: `B → C → A` | Same | Same | **BALANCED** |
| Available KV Cache / Peak KV Usage / Preemptions | `50.51 GiB` / `21.2%–24.3%` / `0` | `50.62 GiB` / `24.4%` / `0` | `50.81 GiB` / `24.3%` / `0` | **No KV pressure / 0 preemptions** |
| Disclosed Asymmetries / Limitations | Native DeepGEMM uses lossy UE8M0 scales (`int32`); GPU clock/power not locked or logged | Missing RTX PRO 6000 Triton tuned JSON (ran default config); clock/power not locked | Exact FP32 scales; clock/power not locked; `R1/R2` swing reached `7.1%` at `c=16, in=1024` | **Disclosed** |

### 3.2 Aggregated Stage 4 Serving Summary (2-Round Medians) **[Measured Fact]**

All 36 runs passed `verify summarize-serve` (`passed=true`, `failed_total=0`, `tail_latency_stable=true`). Both winning and non-winning cells for Group C are shown verbatim:

| Cell (`conc`, `in`, `out=128`) | Metric | Group A (`Native Auto`) | Group B (`Triton`) | Group C (`HyperGEMM fp32_det`) | C vs A | C vs B | Fastest |
|---|---|---:|---:|---:|---:|---:|---|
| **`c=1, in=1024`** (`2×32` req) | TTFT p50 / p99 (ms) | `42.13` / `71.07` | `35.19` / `44.66` | `34.60` / `45.45` | `-17.86%` | `-1.66%` | **C** (p50) |
| | TPOT p50 / p99 (ms) | `5.048` / `5.069` | **`4.455`** / `4.467` | `5.148` / `5.188` | `+1.99%` | `+15.57%` | **B** |
| | Output TP (tok/s) | `186.30` | **`212.51`** | `185.62` | `-0.36%` | `-12.65%` | **B** |
| **`c=1, in=4096`** (`2×32` req) | TTFT p50 / p99 (ms) | **`101.30`** / `126.50` | `103.44` / `122.67` | `104.41` / `120.24` | `+3.07%` | `+0.93%` | **A** (p50) |
| | TPOT p50 / p99 (ms) | `5.218` / `5.245` | **`4.620`** / `4.647` | `5.316` / `5.338` | `+1.87%` | `+15.05%` | **B** |
| | Output TP (tok/s) | `166.92` | **`184.78`** | `163.92` | `-1.80%` | `-11.29%` | **B** |
| **`c=1, in=8192`** (`2×32` req) | TTFT p50 / p99 (ms) | `237.60` / `270.96` | `251.02` / `268.52` | **`236.85`** / `267.13` | `-0.31%` | `-5.64%` | **C** (tied A) |
| | TPOT p50 / p99 (ms) | `5.466` / `5.494` | **`4.869`** / `4.894` | `5.558` / `5.588` | `+1.67%` | `+14.15%` | **B** |
| | Output TP (tok/s) | `136.96` | **`146.93`** | `135.34` | `-1.18%` | `-7.89%` | **B** |
| **`c=16, in=1024`** (`2×64` req) | TTFT p50 / p99 (ms) | `230.25` / `319.73` | `233.76` / `331.91` | **`199.10`** / `301.27` | `-13.53%` | `-14.83%` | **C** (high R1/R2 var) |
| | TPOT p50 / p99 (ms) | `14.519` / `15.705` | `12.345` / `13.720` | **`11.970`** / `13.636` | `-17.56%` | `-3.04%` | **C** (R2 overlaps B) |
| | Output TP (tok/s) | `983.85` | `1139.28` | **`1176.26`** | `+19.56%` | `+3.25%` | **C** (R2 overlaps B) |
| **`c=16, in=4096`** (`2×64` req) | TTFT p50 / p99 (ms) | **`583.56`** / `1519.65` | `760.29` / `1626.77` | `755.89` / `1525.51` | **`+29.53%`** | `-0.58%` | **A** |
| | TPOT p50 / p99 (ms) | `22.944` / `27.067` | `20.169` / `24.909` | **`19.430`** / `24.108` | `-15.32%` | `-3.67%` | **C** (B R2=19.13) |
| | Output TP (tok/s) | `575.01` | `624.06` | **`642.81`** | `+11.79%` | `+3.01%` | **C** (B R2=638.4) |
| **`c=16, in=8192`** (`2×64` req) | TTFT p50 / p99 (ms) | `1273.83` / `3925.09` | `1342.57` / `4137.40` | **`1267.27`** / `3891.06` | `-0.51%` | `-5.61%` | **C** (consistent R1/R2) |
| | TPOT p50 / p99 (ms) | `41.142` / `46.753` | `38.678` / `46.119` | **`37.484`** / `45.393` | `-8.89%` | `-3.09%` | **C** (consistent R1/R2) |
| | Output TP (tok/s) | `316.93` | `324.77` | **`339.11`** | `+7.00%` | `+4.41%` | **C** (consistent R1/R2) |

### 3.3 Complete 36 Raw Stage 4 Runs & Round-to-Round Volatility **[Measured Fact]**

| Cell | Group | Round | Completed / Failed | In / Out Tokens | Duration (s) | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | Out TP (tok/s) | Total TP (tok/s) | R1 vs R2 OutTP Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1, in=1024` | `A_native_auto` | 1 | 32 / 0 | 32768 / 4096 | 21.88 | 40.96 / 53.68 | 5.048 / 5.070 | 187.22 | 1684.98 | |
| `c=1, in=1024` | `A_native_auto` | 2 | 32 / 0 | 32768 / 4096 | 22.10 | 43.29 / 88.46 | 5.048 / 5.068 | 185.38 | 1668.43 | `-0.98%` |
| `c=1, in=1024` | `B_triton` | 1 | 32 / 0 | 32768 / 4096 | 19.33 | 37.04 / 49.76 | 4.451 / 4.462 | 211.88 | 1906.90 | |
| `c=1, in=1024` | `B_triton` | 2 | 32 / 0 | 32768 / 4096 | 19.22 | 33.33 / 39.55 | 4.458 / 4.471 | 213.14 | 1918.23 | `+0.59%` |
| `c=1, in=1024` | `C_hypergemm` | 1 | 32 / 0 | 32768 / 4096 | 21.94 | 31.71 / 38.98 | 5.147 / 5.161 | 186.68 | 1680.10 | |
| `c=1, in=1024` | `C_hypergemm` | 2 | 32 / 0 | 32768 / 4096 | 22.19 | 37.50 / 51.91 | 5.150 / 5.215 | 184.57 | 1661.14 | `-1.13%` |
| `c=1, in=4096` | `A_native_auto` | 1 | 32 / 0 | 131072 / 4096 | 24.59 | 101.93 / 140.05 | 5.216 / 5.249 | 166.58 | 5497.12 | |
| `c=1, in=4096` | `A_native_auto` | 2 | 32 / 0 | 131072 / 4096 | 24.49 | 100.67 / 112.94 | 5.220 / 5.241 | 167.27 | 5519.89 | `+0.41%` |
| `c=1, in=4096` | `B_triton` | 1 | 32 / 0 | 131072 / 4096 | 22.17 | 103.01 / 128.61 | 4.618 / 4.650 | 184.77 | 6097.42 | |
| `c=1, in=4096` | `B_triton` | 2 | 32 / 0 | 131072 / 4096 | 22.16 | 103.88 / 116.73 | 4.622 / 4.645 | 184.80 | 6098.32 | `+0.01%` |
| `c=1, in=4096` | `C_hypergemm` | 1 | 32 / 0 | 131072 / 4096 | 24.96 | 103.43 / 123.90 | 5.313 / 5.338 | 164.10 | 5415.21 | |
| `c=1, in=4096` | `C_hypergemm` | 2 | 32 / 0 | 131072 / 4096 | 25.02 | 105.39 / 116.59 | 5.318 / 5.337 | 163.73 | 5403.19 | `-0.22%` |
| `c=1, in=8192` | `A_native_auto` | 1 | 32 / 0 | 262144 / 4096 | 29.95 | 238.15 / 278.10 | 5.465 / 5.502 | 136.74 | 8888.21 | |
| `c=1, in=8192` | `A_native_auto` | 2 | 32 / 0 | 262144 / 4096 | 29.86 | 237.04 / 263.81 | 5.468 / 5.485 | 137.18 | 8916.61 | `+0.32%` |
| `c=1, in=8192` | `B_triton` | 1 | 32 / 0 | 262144 / 4096 | 27.89 | 251.71 / 269.68 | 4.866 / 4.896 | 146.87 | 9546.29 | |
| `c=1, in=8192` | `B_triton` | 2 | 32 / 0 | 262144 / 4096 | 27.86 | 250.33 / 267.35 | 4.871 / 4.892 | 147.00 | 9555.24 | `+0.09%` |
| `c=1, in=8192` | `C_hypergemm` | 1 | 32 / 0 | 262144 / 4096 | 30.39 | 239.90 / 266.72 | 5.555 / 5.591 | 134.79 | 8761.25 | |
| `c=1, in=8192` | `C_hypergemm` | 2 | 32 / 0 | 262144 / 4096 | 30.14 | 233.80 / 267.53 | 5.560 / 5.586 | 135.89 | 8832.79 | `+0.82%` |
| `c=16, in=1024` | `A_native_auto` | 1 | 64 / 0 | 65536 / 8192 | 8.15 | 235.49 / 322.33 | 14.159 / 15.229 | 1004.80 | 9043.22 | |
| `c=16, in=1024` | `A_native_auto` | 2 | 64 / 0 | 65536 / 8192 | 8.51 | 225.02 / 317.13 | 14.878 / 16.182 | 962.90 | 8666.09 | **`-4.17%`** |
| `c=16, in=1024` | `B_triton` | 1 | 64 / 0 | 65536 / 8192 | 7.25 | 238.75 / 336.55 | 12.403 / 13.838 | 1130.02 | 10170.17 | |
| `c=16, in=1024` | `B_triton` | 2 | 64 / 0 | 65536 / 8192 | 7.13 | 228.77 / 327.27 | 12.287 / 13.602 | 1148.54 | 10336.87 | `+1.64%` |
| `c=16, in=1024` | `C_hypergemm` | 1 | 64 / 0 | 65536 / 8192 | 6.73 | 182.65 / 304.63 | 11.562 / 13.032 | 1216.82 | 10951.41 | |
| `c=16, in=1024` | `C_hypergemm` | 2 | 64 / 0 | 65536 / 8192 | 7.21 | 215.55 / 297.91 | 12.377 / 14.241 | 1135.70 | 10221.26 | **`-6.67%`** |
| `c=16, in=4096` | `A_native_auto` | 1 | 64 / 0 | 262144 / 8192 | 14.29 | 583.66 / 1519.83 | 22.976 / 27.520 | 573.18 | 18914.85 | |
| `c=16, in=4096` | `A_native_auto` | 2 | 64 / 0 | 262144 / 8192 | 14.20 | 583.47 / 1519.47 | 22.913 / 26.615 | 576.85 | 19036.05 | `+0.64%` |
| `c=16, in=4096` | `B_triton` | 1 | 64 / 0 | 262144 / 8192 | 13.44 | 704.20 / 1635.97 | 21.208 / 25.547 | 609.72 | 20120.84 | |
| `c=16, in=4096` | `B_triton` | 2 | 64 / 0 | 262144 / 8192 | 12.83 | 816.38 / 1617.57 | 19.130 / 24.271 | 638.39 | 21066.91 | **`+4.70%`** |
| `c=16, in=4096` | `C_hypergemm` | 1 | 64 / 0 | 262144 / 8192 | 12.68 | 753.77 / 1528.71 | 19.303 / 23.941 | 646.30 | 21327.85 | |
| `c=16, in=4096` | `C_hypergemm` | 2 | 64 / 0 | 262144 / 8192 | 12.81 | 758.01 / 1522.31 | 19.556 / 24.276 | 639.33 | 21097.94 | `-1.08%` |
| `c=16, in=8192` | `A_native_auto` | 1 | 64 / 0 | 524288 / 8192 | 25.75 | 1272.43 / 3925.83 | 41.103 / 46.473 | 318.18 | 20681.86 | |
| `c=16, in=8192` | `A_native_auto` | 2 | 64 / 0 | 524288 / 8192 | 25.95 | 1275.22 / 3924.36 | 41.182 / 47.034 | 315.67 | 20518.78 | `-0.79%` |
| `c=16, in=8192` | `B_triton` | 1 | 64 / 0 | 524288 / 8192 | 25.26 | 1341.21 / 4129.33 | 38.867 / 46.680 | 324.36 | 21083.19 | |
| `c=16, in=8192` | `B_triton` | 2 | 64 / 0 | 524288 / 8192 | 25.19 | 1343.94 / 4145.46 | 38.490 / 45.559 | 325.19 | 21137.04 | `+0.26%` |
| `c=16, in=8192` | `C_hypergemm` | 1 | 64 / 0 | 524288 / 8192 | 24.14 | 1264.68 / 3876.20 | 37.472 / 45.239 | 339.33 | 22056.47 | |
| `c=16, in=8192` | `C_hypergemm` | 2 | 64 / 0 | 524288 / 8192 | 24.17 | 1269.86 / 3905.91 | 37.495 / 45.546 | 338.89 | 22027.73 | `-0.13%` |

*Note on Stage 0 smoke (`r0`, `n=2`, `in=4096, c=1`)*: `A_native_auto` completed `2/0` (`TTFT=106.40 ms, TPOT=5.191 ms, OutTP=167.10 tok/s`); `C_hypergemm` completed `2/0` (`TTFT=121.81 ms, TPOT=5.299 ms, OutTP=160.90 tok/s`). Excluded from Stage 4 medians by design.

**Round-to-Round Stability Interpretation **[Measured Fact]****:
- At `c=1` (all 3 input lengths) and `c=16, in=8192`, R1 vs R2 OutTP drift is `< 1.15%` for every group — the ordering in those cells is highly repeatable (`c=1`: `B > A ≈ C`; `c=16, in=8192`: `C > B > A`).
- At `c=16, in=1024` (`C` R1=`1216.8` vs R2=`1135.7`, `-6.67%`; `A` `-4.17%`) and `c=16, in=4096` (`B` R1=`609.7` vs R2=`638.4`, `+4.70%`), round-to-round volatility is comparable to the `3.0%–3.3%` median gap between `C` and `B` (`C` R2 overlapped `B` R1/R2 at `in=1024`, and `B` R2 nearly matched `C` R2 at `in=4096`). In contrast, `C` vs `A` at `c=16` (`+11.8%` to `+19.6%` OutTP; `-15.3%` to `-17.6%` TPOT) exceeds R1/R2 variance in every round.

---

## 4. Quality, Parity & Unresolved Numerical Investigation (Stages 1–3)

### 4.1 Single-Layer Qwen3-30B-A3B Smoke (`T_eager=37, T_cg=16`, Synthetic FP8 Weights + FP32 Scales) **[Measured Fact]**

From `extra_logs/smoke_patched_qwen3_ABC.json` on the RTX PRO 6000:

| Group | `w13` Scale Post-Load | `rel_l2` vs FP32 Block-FP8 Ref | `cos` vs FP32 Ref | `rel_l2` vs Unquant BF16 | CUDA Graph Bitwise Equal (`T=16`) |
|---|---|---:|---:|---:|---|
| `A_auto` (`DeepGemmExperts`) | `torch.int32` (UE8M0) | `0.079122` | `0.996867` | `0.080696` | `True` |
| `B_triton` (`TritonExperts`) | `torch.float32` | `0.064002` | `0.997950` | `0.066660` | `True` |
| `C_hypergemm` (`fp32_det`) | `torch.float32` | `0.002344` | `0.999997` | `0.063380` | `True` |
| `C_bf16_atomic` | `torch.float32` | `0.003926` | `0.999992` | `0.063460` | `False` (expected non-det atomics) |

### 4.2 Full-Model Greedy & Teacher-Forcing Parity (Strict Thresholds Unmodified — **FAIL**) **[Measured Fact]**

All 4 prompts from `prompts_quality.json` (`prompt_lens = [14, 13, 24, 17]`, `max_tokens = 128`, `temperature = 0.0`, `seed = 0`, zero runtime errors, zero NaNs, `576/576 = 100%` TF token coverage). Strict verifier thresholds (`exact_match >= 0.50`, `mean_prefix >= 0.50`, `min_prefix >= 0.15`, `TF mean <= 0.05`, `p95 <= 0.15`, `max <= 0.50`) were **not** modified:

| Pair | Official Verifier Status | Greedy Exact / Mean Prefix / Per-Prompt Common Tokens | TF All (`n=576`) `mean` / `p95` / `max` | TF Prompt Tokens (`n=64`) `mean` / `med` / `p95` / `max` | TF Gen Tokens (`n=512`) `mean` / `med` / `p95` / `max` |
|---|---|---|---|---|---|
| **`C_fp32_det` vs `A_native_auto`** | **FAIL** (`rc=1`) | `0/4` / `0.086` / `[6, 20, 12, 6]` (len mismatch `0`) | `0.0697` / `0.2680` / **`6.4126`** | `0.2805` / `0.0760` / `0.8592` / **`6.4126`** | `0.0434` / `0.0070` / `0.1852` / `0.8859` |
| **`C_fp32_det` vs `B_triton`** | **FAIL** (`rc=1`) | `0/4` / `0.080` / `[6, 18, 11, 6]` (len mismatch `0`) | `0.0746` / `0.3034` / **`3.2814`** | `0.2577` / `0.0930` / `0.9324` / **`3.2814`** | `0.0517` / `0.0045` / `0.2396` / `1.4987` |
| **`C_bf16_atomic` vs `B_triton`** | **FAIL** (`rc=1`) | `0/4` / `0.105` / `[19, 18, 11, 6]` (len mismatch `0`) | `0.0687` / `0.3139` / **`3.0542`** | `0.2171` / `0.0534` / `0.4763` / **`3.0542`** | `0.0502` / `0.0046` / `0.2530` / `1.6751` |
| *Cross-check*: `A_native_auto` vs `B_triton` | *(offline audit)* | `0/4` / `0.291` / `[39, 18, 11, 81]` | *(different gen seqs)* | `0.1991` / `0.0766` / `0.4678` / **`3.1312`** | *(different gen seqs)* |
| *Cross-check*: `C_bf16_atomic` vs `C_fp32_det` | *(offline audit, B seqs)* | `0/4` / `0.244` / `[6, 20, 12, 87]` | `0.0491` / `0.2264` / `0.9749` | `0.1172` / `0.0639` / `0.3459` / `0.9749` | `0.0406` / `0.0034` / `0.2060` / `0.6161` |

### 4.3 Full-Model WikiText-2 Perplexity (`lm_eval`, `limit=64`) **[Measured Fact]**

| Group | Effective Samples | `word_perplexity` | `word_perplexity_stderr` | `byte_perplexity` | `bits_per_byte` | Relative Delta vs Ref (Gate `<= 1.5%`) |
|---|---:|---:|---|---:|---:|---:|
| `A_native_auto` | `62` | `11.1969` | `N/A` | `1.5710` | `0.6517` | Baseline A |
| `B_triton` | `62` | `11.1730` | `N/A` | `1.5704` | `0.6511` | Baseline B |
| `C_bf16_atomic` | `62` | `11.1680` | `N/A` | `1.5703` | `0.6510` | `-0.045%` vs B (PASS gate) |
| `C_hypergemm_fp32_det` | `62` | `11.1595` | `N/A` | `1.5701` | `0.6508` | `-0.334%` vs A / `-0.121%` vs B (PASS gate) |

**Strict Interpretation Boundary**: `lm_eval` evaluated only `62` effective WikiText-2 segments (`limit=64`) and reported `stderr = N/A`. The observed `-0.12%` to `-0.33%` point-estimate differences **MUST NOT be interpreted as statistically significant quality improvement**; they only confirm the absence of catastrophic perplexity degradation across all four configurations.

### 4.4 Critical Unresolved Numerical Finding: Systematic `pos=1` Logprob Divergence **[Measured Fact + Competing Hypotheses]**

Inspecting individual Teacher-Forcing outliers reveals a sharp, reproducible pattern across **all four prompts** at `pos=1` (the logprob of the 2nd prompt token, predicted directly from `pos=0`, the very first token of each prompt):

| Sequence | `pos=1` Token ID | Group A (`DeepGEMM`) | Group B (`Triton`) | Group C (`fp32_det`, both runs) | Group C (`bf16_atomic`) | `pos=2` (all 4 groups for comparison) |
|---|---:|---:|---:|---:|---:|---|
| `seq=0` | `20772` | `-7.2877` | `-4.1565` | **`-0.8751`** | **`-1.1023`** | A `-0.704` / B `-0.646` / C `-0.682` / bf16 `-0.640` |
| `seq=1` | `264` | `-1.6399` | `-1.9843` | **`-0.6080`** | **`-0.5465`** | A `-7.329` / B `-7.448` / C `-7.561` / bf16 `-7.453` |
| `seq=2` | `374` | `-0.6854` | `-0.6555` | **`-0.2901`** | **`-0.2918`** | A `-0.181` / B `-0.191` / C `-0.179` / bf16 `-0.166` |
| `seq=3` | `5612` | `-6.5423` | `-6.8148` | **`-4.7057`** | **`-4.8293`** | A `-0.204` / B `-0.187` / C `-0.182` / bf16 `-0.166` |

**Why this CANNOT be dismissed as "benign quantization error"**:
1. While `A` vs `B` also diverges strongly at `seq=0 pos=1` (`-7.2877` vs `-4.1565`, `|Δ|=3.1312`), **Group C shifts `pos=1` logprobs systematically upward (less negative) relative to BOTH A and B on all 4 out of 4 prompts**, while `pos >= 2` tracks much more closely (`GEN_TOKS` median `|dlogprob| = 0.0045–0.0070`).
2. Furthermore, `A vs B` Greedy common-prefix ratio is `0.291` (`[39, 18, 11, 81]`), whereas `C vs A` (`0.086`, `[6, 20, 12, 6]`) and `C vs B` (`0.080`, `[6, 18, 11, 6]`) diverge substantially earlier.

**Competing Hypotheses Retained (All Unresolved in M7)**:
- **Hypothesis N1 (First-token massive activation outlier + quantization/scale semantics)**: Attention-sink / `pos=0` hidden states in Qwen3 often contain extreme channel magnitudes; differing 1×128 dynamic FP8 scaling (`UE8M0` power-of-two vs FP32 exact scale vs `a_scale_eps=1e-12` vs fused FP32 SwiGLU-to-FP8 quant) may diverge drastically specifically on `pos=0` outliers and cascade through 48 Top-8 sparse routing layers.
- **Hypothesis N2 (Unruled-out implementation or vLLM adapter bug affecting `pos=0`, prefill, or scale handling)**: A subtle defect in `HyperGemmFusedMoEExperts` (e.g., `w1_scale` / `w2_scale` layout/preprocessing under real vLLM checkpoint loading, `a_scale_eps` clamping, `s_tok` / `token_map` / `inverse_map` handling at `t=0`, or `fc1_swiglu_quant_kernel` / `det_reduce_fp32_kernel` under real Qwen3 outlier ranges) cannot be ruled out from M7 data alone.
- **Required Follow-Up (Deferred until post-review)**: Dump real Layer-0..Layer-47 MoE inputs/outputs on `seq=0` (`pos=0..5`) against an exact FP32 dequantized reference on real `Qwen/Qwen3-30B-A3B-FP8` weights to establish ground truth at `pos=1`.

---

## 5. Stage 5 `nsys` Kernel Analysis & Re-Verification of Performance Explanations

### 5.1 Single-Layer Qwen3-30B-A3B (`stage5_trace_proof`, `T=37`) **[Measured Fact]**

From `traces/nsys_qwen3_{A_auto,B_triton,C_hypergemm}_kernels.csv`:
- **Group A (`A_auto`, DeepGEMM)**: Total GPU time = **`0.430 ms`** — `sm120_fp8_fp4_gemm_1d1d_impl` FC1 `0.251 ms` (`58.2%`) + FC2 `0.142 ms` (`33.1%`) + `_silu_mul_quant_fp8_packed_kernel` `0.013 ms` + `_fwd_kernel_ep_{gather,scatter_2}` `0.009 ms` + router/gating/quant `0.015 ms`.
- **Group B (`B_triton`)**: Total GPU time = **`0.374 ms`** — `fused_moe_kernel` (n=2) `0.354 ms` (`94.8%`) + quant/act_and_mul/align/sort/sum/router `0.020 ms`.
- **Group C (`C_hypergemm`)**: Total GPU time = **`0.370 ms`** — `fc1_swiglu_quant_kernel<16,128,64>` `0.237 ms` (`64.1%`) + `fc2_grouped_finalize_kernel<16,128,128>` `0.118 ms` (`31.9%`) + `det_reduce_fp32_kernel` `0.004 ms` + `quant_and_route_small_kernel` `0.003 ms` + router/gating `0.008 ms`.

### 5.2 Full 48-Layer `Qwen/Qwen3-30B-A3B-FP8` `nsys` Breakdown (`--cuda-graph-trace=node`) **[Measured Fact]**

Captured via offline `LLM.generate` (`VLLM_ENABLE_V1_MULTIPROCESSING=0`, 1 capture per regime per backend):
- `r1_prefill4096`: 1 prompt, `in=4096, out=1` (48 layers × 1 prefill step).
- `r2_decode_b1`: 1 prompt, `in=16, out=32` (48 layers × 1 prefill step of 16 tokens + 48 layers × 31 decode steps at `T=1`).
- `r3_decode_b16`: 16 prompts, `in=16, out=32` (48 layers × 1 prefill step of 256 tokens + 48 layers × 31 decode steps at `T=16`).

#### Full-Capture GPU Kernel Time Sums (ms & % of Total GPU Kernel Time)

| Regime | Group | Total GPU (ms) | **MoE Total (ms / %)** | MoE FC1 (+SwiGLU) | MoE FC2 | MoE Standalone SwiGLU / Quant | MoE Route / Permute / Scatter | MoE Reduce / Combine | **Non-MoE Total (ms / %)** | Non-MoE Attn + QKV/O Linear |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`r1_prefill4096`** | **A** | `82.82` | `42.07 (50.8%)` | `20.33` | `11.45` | `4.52` | `2.27` | `3.49` | `40.74 (49.2%)` | `23.69 + 11.15` |
| | **B** | `84.73` | `44.45 (52.5%)` | `36.27` (FC1+FC2) | — | `3.83` | `0.97` | `3.38` | `40.28 (47.5%)` | `23.70 + 11.09` |
| | **C** | `88.22` | `47.81 (54.2%)` | `30.71` (fused) | `12.07` | `0.39` | `1.31` | `3.33` | `40.42 (45.8%)` | `23.76 + 11.15` |
| **`r2_decode_b1`** | **A** | `186.73` | `78.42 (42.0%)` | `32.10` | `18.16` | `9.53` | `14.39` | `4.24` | `108.31 (58.0%)` | `28.71 + 45.54` |
| | **B** | `165.90` | `60.80 (36.7%)` | `44.84` (FC1+FC2) | — | `9.15` | `4.80` | `2.02` | `105.10 (63.3%)` | `28.67 + 45.47` |
| | **C** | `183.59` | `79.45 (43.3%)` | `43.33` (fused) | `24.02` | `4.24` (incl. route) | `4.38` | `3.47` | `104.15 (56.7%)` | `28.65 + 45.48` |
| **`r3_decode_b16`** | **A** | `435.46` | `320.85 (73.7%)` | `175.36` | `84.51` | `40.32` (`34.71` SwiGLU) | `15.96` | `4.69` | `114.61 (26.3%)` | `16.65 + 52.05` |
| | **B** | `338.11` | `233.49 (69.1%)` | `210.32` (FC1+FC2) | — | `10.21` | `10.82` | `2.15` | `104.62 (30.9%)` | `16.46 + 47.96` |
| | **C** | `344.77` | `239.80 (69.6%)` | `150.77` (fused) | `75.52` | `4.09` (incl. route) | `5.37` | `4.05` | `104.97 (30.4%)` | `16.43 + 48.19` |

#### SQLite Timestamp Isolation: Step-1 Prefill (48 layers) vs Pure 31 Decode Steps (1488 layers) **[Measured Fact]**

Splitting `CUPTI_ACTIVITY_KIND_KERNEL` strictly by start timestamp separates the initial prefill pass from the 31 pure decode steps for the core MoE GEMM kernels:

| Regime | Group | Step-1 Prefill GEMM (`48` layers) | Pure 31-Step Decode GEMM (`1488` layers) | Decode GEMM ms/step | Decode GEMM µs/layer |
|---|---|---:|---:|---:|---:|
| **`r2_decode_b1`** (`in=16` → `T=1`) | `A` (`DeepGEMM` FC1+FC2) | `3.22 + 1.64 = 4.86 ms` | `28.88 + 16.52 = 45.40 ms` | `1.464 ms` | `30.51 µs` |
| | `B` (`Triton fused_moe`) | `4.02 ms` (`96` calls) | **`40.82 ms`** (`2976` calls) | **`1.317 ms`** | **`27.43 µs`** |
| | `C` (`HyperGEMM` FC1+FC2) | `2.83 + 1.42 = 4.26 ms` | `40.50 + 22.60 = 63.10 ms` | `2.035 ms` | `42.40 µs` |
| **`r3_decode_b16`** (`in=256` → `T=16`) | `A` (`DeepGEMM` FC1+FC2) | `10.02 + 5.37 = 15.39 ms` | `165.34 + 79.14 = 244.48 ms` | `7.886 ms` | `164.30 µs` |
| | `B` (`Triton fused_moe`) | `13.45 ms` (`96` calls) | **`196.87 ms`** (`2976` calls) | **`6.351 ms`** | **`132.30 µs`** |
| | `C` (`HyperGEMM` FC1+FC2) | `8.99 + 4.61 = 13.60 ms` | `141.78 + 70.92 = 212.69 ms` | `6.861 ms` | `142.94 µs` |

### 5.3 Re-Verification #1 & #2: Persistent Grid Launch vs Effective Compute Tiles vs SM Utilization at Qwen3 `T=1`

*(Explicitly correcting an earlier summary misstatement that wrote `96` tiles for FC1 instead of `48`.)*

| Kernel (`Qwen3 T=1, E=128, top_k=8, H=2048, I=768`) | Actual Launched Persistent Grid (`gridX`) **[Measured Fact]** | Block / Regs / SMEM & Occupancy Ceiling **[Measured Fact + Deduction]** | Effective Compute Tile Formula **[Source-Verified Deduction]** | Effective Compute Tiles (`total_tiles`) **[Source-Verified Deduction]** | Active Compute CTAs / `188` SMs **[Source-Verified Deduction]** | Idle Early-Exit CTAs |
|---|---|---|---|---:|---:|---:|
| **`C`: `fc1_swiglu_quant_kernel<16,128,64,5,1,8>`** (`fused_moe_fp8.cu:449, 470-481, 1471`) | **`188` CTAs** (`props.sm_count`) | `blkX=384, regs=168, smem=88,256 B` → max `1 CTA/SM` (`88.3 KB > 50%` of `102.4 KB` + `__launch_bounds__(384, 1)`) | Gate and Up are **fused inside the same output tile**: `num_n_tiles = I / 128 = 768 / 128 = 6`; `8` active experts × `e_mt = ceil(1/16) = 1` × `6` | **`48`** | **`48 / 188 = 25.5%`** | `140` (`74.5%`) scan `m_offsets[0..128]` and exit |
| **`C`: `fc2_grouped_finalize_kernel<16,128,128,5,1,8>`** (`fused_moe_fp8.cu:1291, 1525`) | **`188` CTAs** (`props.sm_count`) | `blkX=384, regs=168, smem=92,240 B` → max `1 CTA/SM` | `num_n_tiles = H / 128 = 2048 / 128 = 16`; `8` active experts × `e_mt = 1` × `16` | **`128`** | **`128 / 188 = 68.1%`** | `60` (`31.9%`) scan `m_offsets` and exit |
| **`B`: `fused_moe_kernel` (FC1 / FC2 at `T=1`)** | **`192`** (FC1) / **`256`** (FC2) | `blkX=128, regs=58/64, smem=30,720 B` → up to `3 CTAs/SM` | Non-persistent 1-CTA-per-tile grid (Gate & Up unfused in FC1, finer N-tiling) | `192` / `256` launched CTAs (with empty-block masking inside grid) | Up to `100%` SM coverage possible (exact hardware SM% requires NCU) | Masked blocks exit |
| **`A`: `deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl`** | **`188` CTAs** | `blkX=384, regs=168, smem=100,608 B` → `1 CTA/SM` | Persistent grid over masked/grouped tiles | *(external binary; not inspected)* | *(requires NCU)* | *(requires NCU)* |

- **[Source-Verified Deduction]**: In `r2_decode_b1`, HyperGEMM's pure 31-step decode GEMM time (`63.10 ms`) exceeds Triton's (`40.82 ms`) by `22.28 ms` (`+0.719 ms/step`), which closely tracks the measured Stage 4 `c=1` TPOT difference (`5.148 - 4.455 = +0.693 ms/tok` at `in=1024`). Because HyperGEMM FC1 activates only **`48 / 188` (`25.5%`)** SMs and FC2 activates **`128 / 188` (`68.1%`)** SMs with `1 CTA/SM` and no Split-K, heavy SM under-utilization is strongly implicated as a primary contributor to `c=1` TPOT lag.
- **[Unverified Hypothesis / NCU Missing]**: Exact hardware SM Active Cycles %, Achieved Occupancy, DRAM Bandwidth %, and Warp Stall reasons were **not** measured because `ncu` failed on the cloud host (`ERR_NVGPUCTRPERM`, `rc=3`). Thus the above active-CTA fractions (`25.5%` and `68.1%`) are upper-bound tile-to-SM occupancy ratios, not measured hardware SM utilization counters.

### 5.4 Re-Verification #3: Why Pure `r3_decode_b16` Has Triton Slightly Faster (`233.5` vs `239.8 ms`) While Real `c=16` Serving Shows Higher Throughput for HyperGEMM

We explicitly separate facts from unverified hypotheses here, because **no `nsys` trace was collected during live `vllm serve` runs**:

1. **Measured Facts**:
   - In offline `r3_decode_b16` (`in=16, out=32`, fixed `B=16`), total MoE GPU kernel time is `233.49 ms` (`B_triton`) vs `239.80 ms` (`C_hypergemm`, `+2.7%` slower) vs `320.85 ms` (`A_native_auto`). Breaking down MoE: `B`'s `fused_moe_kernel` (`210.32 ms`) is faster than `C`'s `FC1+FC2` (`226.29 ms`, `+7.6%`), while `C`'s auxiliary MoE kernels (`quant+route+reduce = 13.51 ms`) save `9.66 ms` vs `B`'s (`quant+align+swiglu+sum = 23.17 ms`).
   - In live Stage 4 `vllm serve` at `c=16` (`in ∈ {1024, 4096, 8192}`, `out=128`, `max_num_batched_tokens=8192`), `C` beats `B` on 2-round median OutTP across all three lengths (`+3.25%`, `+3.01%`, `+4.41%`) and TPOT (`-3.04%`, `-3.67%`, `-3.09%`), and beats `A` by `+7.00%` to `+19.56%` OutTP.
   - However, at `c=16, in=1024` and `in=4096`, round-to-round volatility (`C` `-6.67%` at `in=1024`, `B` `+4.70%` at `in=4096`) is as large as the `3.0%–3.3%` median margin between `C` and `B`. Only at `c=16, in=8192` (`C`: `339.3 / 338.9` vs `B`: `324.4 / 325.2 tok/s`, `<0.3%` R1/R2 variance) and in `c=1, in=8192` TTFT (`C`: `236.85 ms` vs `B`: `251.02 ms`, `-5.64%`) is `C > B` cleanly separated across both rounds.
   - In `r1_prefill4096` (`T=4096`), `C`'s `fc1_b_swiglu_quant_kernel` (`30.71 ms`) + `fc2` (`12.07 ms`) = `42.78 ms` is slower than both `A` (`20.33 + 11.45 + 4.11 = 35.89 ms`) and `B` (`36.27 + 2.73 = 39.00 ms`), aligning directionally with `c=16, in=4096` where `A` achieved much lower TTFT (`583.56 ms` vs `C` `755.89 ms` / `B` `760.29 ms`).

2. **Unverified Hypotheses (Cannot Be Proven Without Live-Serving `nsys` + Locked Clocks)**:
   - **Hypothesis S1 (Chunked prefill / mid-batch `T` mix in live `vllm serve`)**: Live `vllm serve` at `c=16` with `in=1024/4096/8192` continuously mixes chunked-prefill batches (`T ∈ [64, 8192]`) with variable decode batches (`T ≤ 16`). HyperGEMM may outperform untuned default Triton at intermediate/large chunk sizes (e.g., `T=256..2048` or `T=8192`, suggested by `in=8192 c=1` TTFT `-5.64%`, `in=1024 c=1` TTFT `-1.66%`, and single-layer `T=37` `0.370 vs 0.374 ms`), whereas `r3_decode_b16` only measured `in=16` (`T=256` for 1 step + `T=16` for 31 steps).
   - **Hypothesis S2 (Kernel launch / graph bubble overhead)**: Per MoE layer, HyperGEMM dispatches 4 kernels (`quant_and_route`, `fc1`, `fc2`, `det_reduce`) versus Triton's 6–7 kernels (`count_and_sort`, `moe_align`, `quant`, `fc1`, `act_and_mul`, `quant`, `fc2`, `moe_sum`). Inter-kernel launch/sync bubbles not summed in `cuda_gpu_kern_sum` may slightly favor HyperGEMM during continuous batching.
   - **Hypothesis S3 (Run-to-run clock/thermal/scheduler noise at `in=1024/4096`)**: Without GPU clock locking and with only 2 rounds, part or all of the `3.0%–3.3%` `C vs B` difference at `in=1024` and `in=4096` could be measurement noise.
   - **Methodological Rule**: Single-shot offline `nsys` traces (`r1/r2/r3`) are **not** used as causal proof for all live serving cells; they provide supporting kernel-level diagnostics for isolated `T=4096`, `T=1`, and `T=16` shapes only.

---

## 6. Stage 6 NCU Status & Consolidated Experimental Limitations

1. **NCU Unavailable on Cloud Host (`stage6_status.json`)**: `{"status": "UNAVAILABLE_ON_HOST", "rc": 3}` (`ERR_NVGPUCTRPERM`, host `RmProfilingAdminOnly=1`). No host kernel module parameters were modified. Consequently, M7 has **no hardware performance counters** (Tensor Core pipe %, DRAM/L2 hit/BW %, actual SM Active %, warp stall reasons) on the RTX PRO 6000.
2. **Unresolved Full-Model Numerical Divergence**: Strict Greedy (`0/4`) and Teacher-Forcing (`max |dlogprob| = 6.41 / 3.28 / 3.05` concentrated at `pos=1` across all 4 prompts) **FAILED** their unmodified thresholds. No BF16/FP32 unquantized full-model reference or per-layer activation dump was collected on the cloud before instance termination; root cause (outlier quantization semantics vs adapter/kernel bug) remains **open**.
3. **WikiText-2 PPL Statistical Power**: `limit=64` (`62` effective segments) with `stderr=N/A` is a smoke-level sanity check, not a statistically powered quality comparison.
4. **Serving Measurement Precision**: Only 2 interleaved rounds were run; GPU clocks, temperature, and power were not locked or sampled during Stage 4; `c=16, in=1024` and `in=4096` exhibited `4.2%–6.7%` round-to-round swings.
5. **Triton Baseline Tuning**: Group B ran vLLM's stock `--moe-backend triton` without an RTX PRO 6000 tuned config file (authentic out-of-the-box behavior, but not an upper bound on tuned Triton).
6. **Single-Shot Offline `nsys` Scope**: Stage 5b `nsys` traces ran under offline `LLM.generate` (`in=16` for decode, `in=4096` for prefill) rather than under live `vllm serve` continuous batching (`in=1024/4096/8192`).
7. **`bf16_atomic` Serving Not Benchmarked**: Optional `bf16_atomic` was evaluated in Stage 3 quality/PPL only; Stage 4 serving benchmarked strictly the deterministic exact-FP32 default `fp32_det`.
