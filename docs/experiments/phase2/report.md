# Phase-2 Spike 报告：SM120 低精度 MoE 与 Block-Scaled GEMM 生态审计、四层基线实测与项目价值判断

> **结论先行（先修正 Phase-1 视角）**
> Phase-1 中 `cuBLASLt` 在低精度 MoE 上显得偏弱，**确实不能证明开源生态存在空白**。引入 `FlashInfer 0.7.8`（`cudnn_frost`、`sm12x`、`b12x`、`cutlass`、`frost_low_latency`、`cuTile`）、`CUTLASS 4.x`、`DeepGEMM nv_dev`、`Humming 0.1.21.post1` 与 `Triton 3.9.0` 后：
> 1. **`NVFP4` / `MXFP4×MXFP8` / `MXFP8` 的均匀访存受限 MoE 在 SM120 上已高度收敛**：`T=16..256` 端到端实测已达 **`426.1 GB/s` 实测 DRAM 带宽的 90–95%**，甚至 `T=1`（CUDA Graph）也达 **`64.6–69.6 µs`（物理访存下限 `47.1–49.9 µs` 的 70–73%）**。
> 2. **但三个真实、可量化、尚未被现有 SM120 生态解决的内核级缺口依然存在**：
>    - **缺口 #1（最硬、存量模型最广）**：**精确 FP32-Scale DeepSeek Block FP8（`1×128 / 128×128`）** 在 SM120 上被所有主流库（`CUTLASS 87b`、`FlashInfer SM12xFp8`、`SpecializedFp8Block`、`cuTile`、`Triton`、`Humming`）锁死在半速 legacy `QMMA.16832.F32`（`105.1 TF` 上限），而 `DeepGEMM nv_dev` 硬拒绝精确 FP32 scale（强制转为有损 `UE8M0`）。`Mixtral-8x7B T=1024` 上 `sm12x_dsfp8` 仅 **`60.5 TF`（均匀）/ `50.4 TF`（倾斜）**，几乎退化到 `BF16`（`49.3 TF`）。本轮已在实机验证 **`QMMA.SF` 配合常量 `0x7F` unity scale 与 legacy `QMMA.16832.F32` 在全范围 E4M3 `K=128` 累加下 0-ULP 按位一致（`0/131,072` 差异，完整 23-bit 尾数）且吞吐翻倍（`205.0 TF` vs `105.1 TF`）**。
>    - **缺口 #2（最核心算法/架构创新）**：**倾斜路由（Skewed Routing）下的 `+21%–38%` 静态 Tile 量化惩罚**（`Mixtral T=1024` 静态 `BM=128` 将 `2048` 行填成 `2560` 行，`20/16 = +25.0%`，实测所有后端无一幸免）与**跨 Regime 调度崩塌**（`sm12x_nvfp4` 在 `m_i≤64` 拿第一，但在 `Mixtral T=1024` `m_i=256` 暴跌 **`2.82×`** 至 `91.1 TF`；`b12x_nvfp4` 在 `Qwen3 topk_only T=1024` 暴跌 **`2.13×`**）。
>    - **缺口 #3（最大格式空白）**：**`MXFP4 × MXFP4`（W4A4）** 是纯理论与纯 `CUTLASS` 最快格式（`Mixtral T=1024` `300.6 TF`），但 `FlashInfer`/`vLLM`/`SGLang` 上无可用生产融合内核（`cudnn_frost`/`b12x`/`SM12x`/`frost_ll`/`FlashInfer CUTLASS`/`vLLM CUTLASS` 均不支持或限 SM100；`cuTile` 在 CUDA 13.1 上因 `tileiras 13.2+` 失败），`DeepGEMM nv_dev`（未合入 `main`）grouped 仅 `219.2 TF`（慢于纯 CUTLASS `1.37×`），`Humming` grouped 仅 `120.8 TF`（慢 `2.49×`）。

---

## 0. 实验环境与上游源码快照

| 项目 | 实测值 / 固定版本 |
|---|---|
| GPU | NVIDIA RTX 5060 Ti 16 GB（SM120，`36 SMs`，`99 KiB` opt-in SMEM/SM，`32 MiB` L2，`14.51 GiB` 桌面可用显存） |
| 驱动 / 系统 Toolkit | Driver `595.112.07`（Driver API `13.2`），系统 `CUDA_HOME=/usr/local/cuda-13.1`（`nvcc 13.1.115`，`tileiras 13.1.80`），`g++ 15.2.0` |
| Python 隔离环境 | CPython `3.12.15`，见 [env_pip.txt](env_pip.txt)：`torch 2.15.0+cu132`、`nvidia-cudnn-cu13 9.26.0.51`、`nvidia-cublas 13.4.1.3`、`triton 3.9.0`、`flashinfer-python 0.7.8`、`flashinfer-jit-cache-sm120f 0.7.8+cu130`（AOT 预编译）、`nvidia-cutlass-dsl 4.9.0`、`cuda-tile 1.8.1`、`humming-kernels 0.1.21.post1`、`b12x 0.30.2`（`flashinfer.experimental.b12x` 官方 shim） |
| 上游仓库快照（2026-12-17） | 见 [shas.txt](shas.txt)：`vllm@8d681637ea60`、`sglang@6883d8d09e99`、`flashinfer@78157a9d6116`、`cutlass@39443ce4b67b`、`DeepGEMM@main (09e7d8e7edfb)`、`DeepGEMM@nv_dev (7292e7bd0ef3, PR #324)` |
| 正式工程目录状态 | `HyperGEMM` **保持完全为空**；所有临时代码、日志、原始 CSV 与 `nsys` 报告均位于 `spike_phase2` |
| Profiling 权限 | `RmProfilingAdminOnly=1`（`ncu` 需 root，本轮未用）；`nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi` 非 root 正常 |

---

## 1. 自顶向下：SM120 真实推理计算路径审计

### 1.1 生产框架（vLLM / SGLang / FlashInfer）SM120 调度矩阵

> **关键发现（接线断层）**：`vLLM@8d681637` 与 `SGLang@6883d8d0` **均未接入** `FlashInfer 0.7.8` 的 `cudnn_frost`、`frost_low_latency` 或 `SM12x*`（`cute_dsl/blackwell_sm12x`）新 MoE 后端（全量检索 `oracle/` 与 `moe_runner/` 确认）。

| 量化格式（语义） | vLLM SM120 默认启用 | vLLM 显式 / Opt-in 与 Fallback | SGLang SM120 路径 | FlashInfer 0.7.8 `MoELayer` SM120 后端 | 关键源码守卫 / 限制 |
|---|---|---|---|---|---|
| **NVFP4 × NVFP4**（`UE4M3`, VEC16） | **`FLASHINFER_CUTLASS`**（其次 `VLLM_CUTLASS`） | `TRTLLM`/`CUTEDSL`/`CUTEDSL_BATCHED` 限 SM100；`B12X` 与 `FLASHINFER_B12X` **排除在自动列表外**（需 `--moe-backend b12x/flashinfer_b12x`），见 `nvfp4.py` | `flashinfer_cutlass`（见 `modelopt_quant.py`） | **DEF**: `cudnn_frost_nvfp4`<br>**OPT**: `sm12x_nvfp4`, `b12x_nvfp4`, `cutlass_nvfp4`, `frost_ll_nvfp4`（`T≤8`）, `cudnn_gg_nvfp4`, `cutile_nvfp4` | `FlashInferB12xExperts` 在 `flashinfer_b12x_moe.py:300` 多一次 `output.copy_()`；`cudnn_frost` 仅 CC **12.0**（不含 12.1）且需 `torch≥2.14.1`、`cutlass-dsl≥4.8`、`H,I%128==0`；`cutile_nvfp4` 需 `tileiras≥13.3` |
| **MXFP4 × MXFP4**（`UE8M0`, VEC32, W4A4） | **无原生默认**（除非装有 `DeepGEMM nv_dev`） | `CutlassExpertsMxfp4` 限 **SM100**（`torch_bindings.cpp:899`）；`B12X` 显式拒绝 `A4`；非 GPT-OSS 见 `mxfp4.py:481-492`，跳过 `FLASHINFER_CUTLASS` 退化至 `MARLIN`（W4A16） | 仅 `DeepGEMM nv_dev`（见 `dgw_configurer.py:62-69`）；标准路径 `T≥1024` 启用 contiguous（`deep_gemm_sm120.py:30`） | **仅** `cutile_mxfp4`（OPT，**CUDA 13.1 失败**） | `cudnn_frost`/`b12x`/`SM12x`/`frost_ll`/`FlashInfer CUTLASS`/`cuBLASLt` **全无 W4A4 MXFP4**；`DeepGEMM` PR #324 仍在 `nv_dev` 未合入 `main`；`cutile_mxfp4` 需 `tileiras≥13.2` |
| **MXFP4 × MXFP8**（W4A8 MX） | GPT-OSS: `FLASHINFER_CUTLASS_MXFP4_MXFP8`（`TRITON` 因 99 KiB SMEM 被降级至 `MARLIN` 后）；非 GPT-OSS: **缺失，退化 `MARLIN`** | `--moe-backend b12x`（`w4a8_mx`）、`humming`、`flashinfer_cutlass` | `--moe-runner-backend flashinfer_mxfp4` → `cutlass_fused_moe(MXFP8×MXFP4)`（`mxfp4.py:482-494`） | **DEF**: `cudnn_frost_mxfp4_mxfp8`, `cutile_mxfp4_mxfp8`（13.1 FAIL）<br>**OPT**: `cutlass_mxfp4_mxfp8`, `sm12x_mxfp4_mxfp8`, `frost_ll_mxfp4_mxfp8` | vLLM `mxfp4.py:451-462` 显式因 99 KiB SMEM 将 OAI Triton 降级 |
| **MXFP8 × MXFP8**（`UE8M0`, VEC32） | **`HUMMING`（若安装）否则 `Mxfp8EmulationTritonExperts`（BF16 反量化 Fallback！）** | `TRTLLM`/`DEEPGEMM`（`deep_gemm_moe.py:214`）/`CUTEDSL_BATCHED` 均限 SM100；`TRITON_MXFP8` 限 ROCm；`MARLIN` 仅 W8A16；`vLLM` 的 `_B12X_MOE_MODES` 也未接入 `b12x` 的 `w8a8_mx`（`fused_moe_b12x.py:36-46`） | `deep_gemm`（`nv_dev`）或 `humming` | **DEF**: `cudnn_frost_mxfp8`, `cutile_mxfp8`（13.1 FAIL）<br>**OPT**: `cudnn_gg_mxfp8`, `frost_ll_mxfp8`（另 `b12x` 直接 API 含 `w8a8_mx`） | 典型**框架接线缺口**：`_HUMMING_PREFERRED_CAPABILITIES = {90}`（`humming_priority.py:11`），FlashInfer `cudnn_frost_mxfp8` 已达 94.4% 带宽却未被 vLLM 接入 |
| **DeepSeek Block FP8**（`1×128 / 128×128`, **FP32 scale**） | **`TRITON`**（若未装 `DeepGEMM nv_dev`） | `TRTLLM` 限 SM100；`FLASHINFER_CUTLASS` 限 SM90；`VLLM_CUTLASS` 仅 per-tensor/channel；`DEEPGEMM` 需 `nv_dev` 且强制 **`UE8M0` scale** | `TRITON`（若 `DEEPGEMM_SCALE_UE8M0=True` 且装有 `nv_dev` 则走 DeepGEMM） | **DEF**: `SpecializedFp8BlockConfig`（硬编码 `188 SM` + `E=256,k=8,H=2048,I=512`）<br>**OPT**: `sm12x_dsfp8`, `frost_ll_dsfp8` | `SpecializedFp8Block` 在 36-SM 5060 Ti 上被拒；`SM12xFp8`（`kernel_moe_fp8_gemm.py:75`）与 `SpecializedFp8Block` 均使用半速 legacy `QMMA.16832.F32`；`DeepGEMM`（`csrc/apis/gemm.hpp:124`）**硬拒绝精确 FP32 scale** |
| **FP8 Per-Tensor** | `VLLM_CUTLASS` / `FLASHINFER_CUTLASS` | Dense: `torch._scaled_mm` / `cuBLASLt` | Dense 有 `try_sm120_fp8_linear`（`modelopt_quant.py:711`） | **DEF**: `cutile_fp8_pt`<br>**OPT**: `cutlass_fp8_pt` | `cutlass_fp8_pt` 在 MoE 上实测 `85.5 TF`（确认 F32-acc legacy `QMMA`） |

**补充：Expert Parallelism（EP）与 188-SM 偏置**
- 在 `FlashInfer 0.7.8` `MoELayer` 内，`supports_expert_parallelism = False` 覆盖了 **`cudnn_frost_*`、`frost_low_latency`、`_CutlassRunnerBase`（`runners.py:1844`）、`CuTileBf16Runner`、`SM12x*`、`_B12xRunner`、`SpecializedFp8BlockRunner`、`SpecializedW4A16Runner`**；仅 `B12xW4A16Runner`（`runners.py:10699`）与 `_CudnnGroupedGemmRunnerBase`（`runners.py:11347`）为 `True`。（注：vLLM 的 `FlashInferExperts` 通过外部 `PrepareAndFinalize` + `cutlass_fused_moe(..., ep_size, ep_rank)` 支持 EP。）
- `cudnn_frost` 的 SM120 shortlist 在 **188-SM RTX PRO 6000**（CUDA 13.4）上筛选（`cudnn_frost/README.md:1082`）；其 GATHER/COMBINE 融合与 tiny-token FMA tactic 仅限 SM107a；NVFP4 在 SM120 上不支持 FC1 融合 packed FP4 写回。`SpecializedW4A16Config` 硬编码 `E=128, k=6, H=2688, I=1856, ReLU²` 且要求 CUDA `≥13.2`（`api.py:3281`）。

### 1.2 FlashInfer 0.7.8 SM120 28 个后端实机准入结果

28 个后端中 **22 个全部通过实机执行与精确量化精度校验**（原始 CSV：[fi_moe_probe.csv](fi_moe_probe.csv)、[fi_moe_qwen3_tuned.csv](fi_moe_qwen3_tuned.csv)）；**仅 6 个 `cuTile` FP4/MXFP8 后端失败**，原因全为 CUDA 13.1 `tileiras` 版本不足：

- **需 `tileiras ≥ 13.3`（当前 13.1）**：`cutile_nvfp4`、`cutile_nvfp4_bf16`、`cutile_mxfp4_bf16`（报错 `unpack_from_bytes requires tileiras 13.3 or later`）。
- **需 `tileiras ≥ 13.2`（当前 13.1）**：`cutile_mxfp4`、`cutile_mxfp4_mxfp8`、`cutile_mxfp8`（报错 `float8_e8m0fnu requires tileiras 13.2 or later`）。
- **`cuTile` 仅 2 个可在 13.1 运行**：`cutile_bf16`（`cos=0.99999`）与 `cutile_fp8_pt`（`cos=0.99785`）。
- **另注（scale 契约碎片化）**：FlashInfer 的 SM120 NVFP4 后端存在 **3 套互不兼容**的权重 scale 契约——`Cutlass`/`FrostLL`/`B12xW4A16` 要 swizzled `128×4` E4M3 + `modelopt` 全局 scale（`amax/(448·6)`）；`SM12xNvfp4`/`SM12xNvfp4Bf16` 要 linear E4M3 + `source_format`；`B12xNvfp4`/`CudnnFrostNvfp4` 接收 BF16。`cudnn_gg_nvfp4` 在 `Qwen3-30B-A3B` 上实测 `cos=0.97389`（未复现 README 提及的 21–50% L2 误差 bug，可能已在 cuDNN `9.26.0.51` 修复或仅限特定 shape），但速度比最优后端慢 **2×**。

---

## 2. 四层基线实测结果

- **T1 硬件实测上限**（来自 Phase-1 [spike_phase1_report.md](../phase1/report.md)）：`uint4` DRAM 读 **`426.1 GB/s`**（L2 `1793–2008 GB/s`）；MMA 实测峰值：`BF16 (F32)` **`52.5 TF`**（ridge 123）、`FP8 legacy QMMA.F32` **`105.1 TF`**（ridge 247）、`MXFP8 / W4A8 MX QMMA.SF` **`205.0 / 207.3 TF`**（ridge 481）、`MXFP4 / NVFP4 OMMA.SF` **`414.4 / 414.6 TF`**（ridge 973）。
- **口径说明**：MoE 的 `roof_us = max(bytes_floor / 426.1e3, flops / peak_tf)`，其中 `bytes_floor = 4·T·H + actE·3·H·I·bpw`（理想融合下限，**不含**未融合的中间激活写回 DRAM）；所有 `cold` 均在每次迭代前执行 `128 MiB` L2 flush。

### 2.1 `Qwen3-30B-A3B`（`E=128, top_k=8, H=2048, I=768`）端到端 MoE（T3/T4，已 Autotune）

表内为 **cold 端到端延迟 `µs`（含 BF16 输入量化，括号内为 `% Roofline`）**，数据源 [fi_moe_qwen3_tuned.csv](fi_moe_qwen3_tuned.csv)、[b12x_moe.csv](b12x_moe.csv)、[triton_fp8_moe.csv](triton_fp8_moe.csv)。`T=1` `u` 下限：`49.9 µs`（NVFP4）、`47.1 µs`（W4A8）、`91.4 µs`（MXFP8）、`88.6 µs`（FP8）、`177.2 µs`（BF16）；`T=16/1024` `u` 下限：`797.6/817.0 µs`（NVFP4）、`753.3/772.7 µs`（W4A8）、`1462.1/1481.4 µs`（MXFP8）、`1418.1/1437.5 µs`（DS-FP8）。

| 后端（角色） | 格式 | `cos_sim` | `u T=1` | `u T=4` | `u T=16` | `u T=256` | `u T=1024` | `skew T=1024` | `topk T=1024`（`actE=8`） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sm12x_nvfp4` (FI OPT) | NVFP4 | 0.9739 | **69.6 (72%)** | **235.5 (85%)** | **858.1 (93%)** | **865.3 (93%)** | **914.4 (89%)** | **1058.8 (77%)** | 542.7 (34%) |
| `cudnn_frost_nvfp4` (FI DEF) | NVFP4 | 0.9750 | 79.2 (63%) | 250.5 (80%) | 882.3 (90%) | 926.0 (87%) | 1098.2 (74%) | 1182.3 (69%) | 471.7 (40%) |
| `cutlass_nvfp4` (**vLLM DEF**) | NVFP4 | 0.9751 | 90.8 (55%) | 273.4 (73%) | 890.9 (90%) | 938.0 (86%) | 1120.3 (73%) | 1190.9 (69%) | **463.9 (40%)** |
| `b12x_nvfp4` (FI OPT) | NVFP4 | 0.9749 | 90.2 (55%) | 262.1 (76%) | 878.1 (91%) | 921.6 (87%) | 1186.8 (69%) | 1506.3 (54%) | **990.2 (19%)** |
| `frost_ll_nvfp4` (FI OPT) | NVFP4 | 0.9750 | 77.8 (64%) | 237.6 (84%) | — | — | — | — | — |
| `b12x_w4a16` (FI DEF) | NVFP4×BF16 | 0.9869 | 139.3* | **233.5 (85%)** | 878.9 (91%) | 1086.1 (74%) | 2139.1 (69%) | 3157.0 (47%) | 2095.8 (70%) |
| `sm12x_nvfp4_bf16` (FI OPT) | NVFP4×BF16 | 0.9868 | 79.9 (62%) | 241.7 (83%) | 892.9 (89%) | 1944.6 (41%) | 8124.4 (18%) | 9045.7 (16%) | 8120.3 (18%) |
| `frost_ll_mxfp4_mxfp8` (OPT) | W4A8 MX | 0.9788 | **65.5 (72%)** | **225.3 (84%)** | — | — | — | — | — |
| `b12x_moe_mxfp4_a8` (direct) | W4A8 MX | 0.9784 | 77.8 (61%) | 243.7 (77%) | 829.4 (91%) | **831.8 (91%)** | **961.9 (80%)** | **1266.3 (61%)** | 747.6 (50%) |
| `sm12x_mxfp4_mxfp8` (OPT) | W4A8 MX | 0.9787 | 167.9* | 236.5 (80%) | **825.0 (91%)** | 844.1 (90%) | 997.4 (77%) | 1292.3 (60%) | **725.0 (51%)** |
| `cudnn_frost_mxfp4_mxfp8` (DEF) | W4A8 MX | 0.9787 | 77.2 (61%) | 241.0 (78%) | 834.6 (90%) | 873.5 (87%) | 1064.3 (73%) | 1272.8 (61%) | 737.1 (51%) |
| `cutlass_mxfp4_mxfp8` (**SGL OPT**) | W4A8 MX | 0.9788 | 87.0 (54%) | 329.7 (57%) | 858.1 (88%) | 914.4 (83%) | 1132.6 (68%) | 1389.6 (56%) | 756.7 (49%) |
| `cudnn_frost_mxfp8` (FI DEF) | MXFP8 | 0.9980 | **122.2 (75%)** | **419.2 (87%)** | **1548.3 (94%)** | **1586.7 (92%)** | **1809.1 (82%)** | **2147.6 (69%)** | **1043.5 (36%)** |
| `cudnn_gg_mxfp8` (FI OPT) | MXFP8 | 0.9980 | 179.6 (51%) | 554.0 (66%) | 2114.6 (69%) | 2250.1 (65%) | 2772.0 (53%) | 2709.5 (55%) | 1797.5 (21%) |
| `b12x_moe_mxfp8_a8` (direct) | MXFP8 | 0.9979 | 231.4 (39%) | 640.6 (57%) | 2233.9 (65%) | 2460.7 (60%) | 3206.1 (46%) | 3252.2 (46%) | 1614.8 (23%) |
| `sm12x_dsfp8` (FI OPT) | DS-FP8 | 0.9981 | 117.8 (75%) | **397.3 (89%)** | **1492.0 (95%)** | **1506.3 (94%)** | **1593.3 (90%)** | **2030.9 (71%)** | **1012.7 (73%†)** |
| `frost_ll_dsfp8` (FI OPT) | DS-FP8 | 0.9981 | **117.1 (76%)** | 399.4 (89%) | — | — | — | — | — |
| `triton_fp8_bw` (**vLLM DEF**‡) | DS-FP8 | — | 131.1 | 409.2 | 1508.0 | 1663.6 | 3082.2 (g1+g2=1682) | 3350.5 | 2307.1 (g1+g2=858) |
| `cutlass_fp8_pt` (FI OPT) | FP8 PT | 0.9981 | 120.2 (74%) | 423.9 (84%) | 1510.8 (94%) | 1580.0 (90%) | 1897.5 (76%) | 2371.6 (61%) | 1164.3 (63%†) |
| `cudnn_frost_bf16` (FI DEF) | BF16 | 1.0000 | 205.8 (86%) | 765.6 (93%) | 2912.9 (97%) | 2999.3 (95%) | 3244.0 (88%) | 3848.1 (74%) | 1750.9 (84%) |

*\*标注 `139.3` / `167.9 µs` 受 Python eager 派发开销污染；见下节 CUDA Graph 复现（降至 `68.1` / `71.7 µs`）。*
*† `DS-FP8` 与 `FP8 PT` 的 roof 按 legacy `105.1 TF` 计算；若按 `205.0 TF` `QMMA.SF` 计算，`sm12x_dsfp8` `topk T=1024` 仅 `37%`。*
*‡ `triton_fp8_bw` 中 `e2e` 使用了未融合 PyTorch `F.silu` + FP8 量化（`T=1024` 额外 `+1400 µs`），故同时给出纯 GEMM `g1+g2`。*
*注：`T=1` 对照 T2 `cuBLASLt`（`ms8_graph` 纯 `gateup+down`）：NVFP4 `51.8+29.4 = 81.2 µs`（`T=16`: `983.8 µs`），`sm12x_nvfp4` 端到端反而快于 T2 纯双 GEMM 之和（`69.6` / `858.1 µs`）。*

### 2.2 CUDA Graph 复现：剥离 Python/CuTe-DSL 派发开销（`Qwen3-30B-A3B uniform`）

部分 CuTe-DSL 后端在 eager 模式下单次调用存在 **`~250–350 µs` CPU 派发开销**。使用 CUDA Graph 复现（[fi_moe_cudagraph.csv](fi_moe_cudagraph.csv)）还原真实 GPU 延迟（`µs`）：

| 后端 | `T=1` Eager (cold/hot) | **`T=1` CG (cold/hot)** | `T=1` CG Roof% | `T=4` CG cold (Roof%) | `T=16` CG cold (Roof%) |
|---|---:|---:|---:|---:|---:|
| `b12x_w4a16` | 124.9 / 403.5 | **68.1 / 34.9** | **73.2%** | **231.4 (86.2%)** | 877.6 (90.9%) |
| `sm12x_nvfp4` | 69.6 / 43.3 | **69.6 / 28.7** | 71.6% | 235.5 (84.7%) | **857.1 (93.1%)** |
| `frost_ll_nvfp4` | 77.8 / 58.2 | 77.8 / **24.6** | 64.1% | 237.6 (83.9%) | — |
| `cudnn_frost_nvfp4` | 79.2 / 66.7 | 79.9 / 35.0 | 62.4% | 249.9 (79.8%) | 885.8 (90.1%) |
| `b12x_nvfp4` | 90.5 / 96.5 | 90.1 / 43.0 | 55.3% | 260.1 (76.7%) | 876.7 (91.0%) |
| `cutlass_nvfp4` | 95.2 / 107.1 | 94.2 / 65.6 | 52.9% | 272.4 (73.2%) | 915.5 (87.1%) |
| `frost_ll_mxfp4_mxfp8` | 65.5 / 50.6 | **67.6 / 31.3** | **69.7%** | **223.2 (84.4%)** | — |
| `sm12x_mxfp4_mxfp8` | 138.2 / 414.3 | **71.7 / 28.7** | 65.7% | 235.5 (80.0%) | **824.3 (91.4%)** |
| `cudnn_frost_mxfp4_mxfp8` | 75.1 / 55.6 | 74.0 / 34.8 | 63.6% | 239.6 (78.6%) | 835.6 (90.2%) |
| `cutlass_mxfp4_mxfp8` (untuned) | 109.6 / 100.9 | 108.5 / 89.9 | 43.4% | 327.7 (57.5%) | 1110.0 (67.9%) |
| `sm12x_dsfp8` | 115.7 / 397.6 | **114.7 / 104.0** | **77.3%** | **398.3 (89.0%)** | **1490.9 (95.1%)** |
| `frost_ll_dsfp8` | 118.8 / 112.5 | 116.7 / 102.4 | 75.9% | 399.0 (88.9%) | — |
| `cudnn_frost_mxfp8` | 120.2 / 115.3 | 118.8 / 110.8 | 76.9% | 417.8 (87.5%) | 1547.3 (94.5%) |
| `cudnn_gg_mxfp8` | 180.6 / 379.0 | 176.9 / 160.6 | 51.7% | 551.7 (66.3%) | 2114.9 (69.1%) |

> **关键结论**：在 `T=1` 上，`b12x_w4a16`（`68.1 µs`）距离物理 DRAM 墙（`49.9 µs`）**仅差 `18.2 µs`**（`nsys` 纯 GPU kernel `64.6 µs`，仅差 `14.7 µs`）；`frost_ll_mxfp4_mxfp8`（`67.6 µs`）仅差 `20.5 µs`。**纯 decode `T=1..4` 的理论上限剩余空间已不足 `1.3×`**。

### 2.3 `Mixtral-8x7B`（`E=8, top_k=2, H=4096, I=14336`）端到端 MoE（计算受限 + 倾斜路由）

数据源 [fi_moe_mixtral.csv](fi_moe_mixtral.csv)、[triton_fp8_moe.csv](triton_fp8_moe.csv)。`T=1024` 总计算量 **`721.55 GFLOP`**（`uniform`: `[256]*8`；`skewed_zipf`: `[721, 429, 264, 197, 142, 121, 91, 83]`）。

| 后端 | 格式 | `T=16 u` (µs, Roof%) | `T=256 u` (µs) | `T=256 skew` (µs) | **`T=1024 u` (µs / TF)** | **`T=1024 skew` (µs / TF)** | 倾斜惩罚 |
|---|---|---:|---:|---:|---:|---:|---:|
| `cudnn_frost_nvfp4` | NVFP4 | **1964.7 (94.7%)** | **2084.2** | **2108.9** | **2810.9 / 256.7 TF** | **3495.5 / 206.4 TF** | **+24.4%** |
| `cutlass_nvfp4` | NVFP4 | 1979.4 (94.0%) | 2139.1 | 2180.1 | 2925.5 / 246.6 TF | 3565.6 / 202.4 TF | **+21.9%** |
| `b12x_nvfp4` | NVFP4 | 2053.1 (90.6%) | **5192.7** | **6158.3** | 5649.3 / 127.7 TF | 6714.4 / 107.5 TF | +18.9% |
| `sm12x_nvfp4` | NVFP4 | 2018.3 (92.2%) | 2096.1 | 2966.5 | **7923.7 / 91.1 TF** | **9255.9 / 78.0 TF** | +16.8% |
| `cudnn_frost_mxfp4_mxfp8` | W4A8 MX | 1872.9 (93.8%) | **2077.7** | 2319.4 | **4837.0 / 149.2 TF** | 5863.8 / 123.1 TF | **+21.2%** |
| `cutlass_mxfp4_mxfp8` | W4A8 MX | 1889.3 (93.0%) | 2130.9 | **2296.8** | 5000.2 / 144.3 TF | **5842.0 / 123.5 TF** | **+16.8%** |
| `sm12x_mxfp4_mxfp8` | W4A8 MX | **1870.9 (94.0%)** | 2145.3 | 2753.5 | 7082.0 / 101.9 TF | 8122.4 / 88.8 TF | +14.7% |
| `cudnn_frost_mxfp8` | MXFP8 | 3539.3 (96.4%) | 3711.0 | 3696.6 | **5088.3 / 141.8 TF** | **6429.7 / 112.2 TF** | **+26.4%** |
| `cutlass_fp8_pt` | FP8 PT | **3426.0 (96.6%)** | 3954.3 | 4336.0 | 8437.8 / 85.5 TF | 10002.4 / 72.1 TF | +18.5% |
| **`sm12x_dsfp8`** | **DS-FP8 (FP32)** | 3450.3 (95.9%) | **3698.7** | **5130.6** | **11918.3 / 60.5 TF** | **14310.8 / 50.4 TF** | **+20.1%** |
| **`triton_fp8_bw`‡** | **DS-FP8 (FP32)** | 3462.8 | 4388.9 | 5794.8 | **12383.2 / 58.3 TF** (g1+g2=8200 / 88.0 TF) | **14343.2 / 50.3 TF** (g1+g2=10120) | +15.8% |
| `cudnn_frost_bf16` | BF16 | 6749.2 (98.0%) | 7383.7 | 7859.2 | 14639.8 / 49.3 TF | 17859.6 / 40.4 TF | **+22.0%** |

> **数学验证倾斜惩罚**：`Mixtral T=1024` 静态 `BLOCK_M=128` 下，`uniform` 需要 `8 × 2 = 16` 个 M-tile（`2048` 行），`skewed_zipf`（`[721,429,264,197,142,121,91,83]`）需要 `ceil` 之和 **`20` 个 M-tile（`2560` 行，`20/16 = +25.0%`）**，与实测 `+21.2%–26.4%` 精确吻合。

### 2.4 纯 Grouped GEMM 横向对比（`CUTLASS 4.x` vs `DeepGEMM nv_dev` vs `Humming` vs `cuBLASLt`）

数据源：`cutlass_*.csv`、[deepgemm_exact.txt](deepgemm_exact.txt)、[humming_moe_verified.csv](humming_moe_verified.csv)（`GROUPED_CONTIGUOUS`，已全部通过 `rel_l2` 校验，**含动态激活量化**）、Phase-1 `bench_moe_grouped.csv`。均为 **cold `µs`（括号内 TF 或 GB/s）**。

| 格式 | 库 / 路径 | `qwen3_gup u T=16` | `qwen3_gup u T=1024` | `mixtral_gup u T=1024` | `mixtral_gup skew T=1024` | 备注 |
|---|---|---:|---:|---:|---:|---|
| **MXFP4×MXFP4** | `CUTLASS 4.x` (纯 GEMM) | 570.4 | **641.0** | **1600.5 (300.6 TF)** | **2036.7 (236.2 TF)** | `swap_pp_128x16/32`；`norm_coop_128x128x128` |
| **MXFP4×MXFP4** | `DeepGEMM nv_dev` (`psum=0`) | — | 803.2 (`align=64`) | 2194.4 (219.2 TF) | 2761.7 (174.2 TF) | `align=128`；慢于 CUTLASS **`1.37×`** |
| **MXFP4×MXFP4** | `Humming 0.1.21` (含动量化) | **534.5 (402 GB/s)** | 718.9 | 3981.3 (120.8 TF) | 4122.1 (116.7 TF) | 慢于 CUTLASS **`2.49×`** |
| **NVFP4×NVFP4** | `cuBLASLt` (`ms8_graph`) | 613.2 | 677.1 | **1645.5 (292.3 TF)** | **2002.5 (240.2 TF)** | T2 基线（非真 grouped） |
| **NVFP4×NVFP4** | `CUTLASS 4.x` (纯 GEMM) | 602.1 | 664.6 | 1666.0 (288.7 TF) | 2040.8 (235.7 TF) | 比 MXFP4 慢 ~4%（scale 字节更多） |
| **NVFP4×NVFP4** | `Humming 0.1.21` (含动量化) | **569.3 (400 GB/s)** | 749.6 | 4184.1 (115.0 TF) | 4337.7 (110.9 TF) | |
| **W4A8 MX** | `CUTLASS 4.x` (纯 GEMM) | 574.5 | **653.3** | **2809.9 (171.2 TF)** | **3524.6 (136.5 TF)** | `QMMA.SF` `207.3 TF` 峰值 |
| **W4A8 MX** | `DeepGEMM nv_dev` (`128/32`) | — | 817.6 (`align=64`) | 3156.4 (152.4 TF) | 3892.2 (123.6 TF) | `psum=0, align=128` |
| **W4A8 MX** | `Humming 0.1.21` (含动量化) | **538.6 (399 GB/s)** | 755.7 | 5163.0 (93.2 TF) | 5897.2 (81.6 TF) | |
| **MXFP8×MXFP8** | `cuBLASLt` (`ms8_graph`) | 1060.9 | 1150.8 | **2833.5 (169.8 TF)** | **3700.5 (130.0 TF)** | 倾斜 **+30.6%** |
| **MXFP8×MXFP8** | `CUTLASS 4.x` (纯 GEMM) | 1047.6 | **1117.2 (410 GB/s)** | 3035.1 (158.5 TF) | 3921.9 (122.7 TF) | 倾斜 **+29.2%** |
| **MXFP8×MXFP8** | `DeepGEMM nv_dev` (`32/32`) | — | 1393.7 (`align=32`) | 3734.5 (128.8 TF) | 4909.1 (98.0 TF) | |
| **MXFP8×MXFP8** | `Humming 0.1.21` (含动量化) | **1030.1** | 1233.9 | 5047.4 (95.3 TF) | 6212.6 (77.4 TF) | |
| **FP8 `1×128/128×128` (UE8M0)** | `DeepGEMM nv_dev` (`psum=0`) | 1079.3 (`align=32`) | 1142.8 (`align=32`) | **3032.1 (158.6 TF)** | **4173.9 (115.2 TF)** | 强制 **UE8M0**；`align=64/32` 降为 `140.1/84.5 TF` |
| **FP8 `1×128/128×128` (FP32)** | `CUTLASS 4.x 87b` (纯 GEMM) | 1132.2 | **1161.6** | **4962.2 (96.9 TF)** | **6196.6 (77.6 TF)** | legacy `QMMA.16832.F32` 上限 |
| **FP8 `1×128/128×128` (FP32)** | `Humming 0.1.21` (含动量化) | **983.0 (411 GB/s)** | 1317.9 | OOM (FP32 quant 临时) | OOM | 退化至 `MmaType.MMA`（legacy） |

> *注：未加 `psum=0` 时（`psum=1`，[deepgemm_sm120.csv](deepgemm_sm120.csv)），`DeepGEMM` 在 `mixtral_gup` 上更慢（`fp8_ue8m0_128` `108.1 TF`、`mxfp4` `153.6 TF`）。*

### 2.5 Dense GEMM 横向对比（`sq_4096` / `sq_8192` + 36-SM 退化复现）

数据源：[fi_dense.csv](fi_dense.csv)、[fi_dense_fair.txt](fi_dense_fair.txt)、[deepgemm_sm120.csv](deepgemm_sm120.csv)、[humming_all.csv](humming_all.csv)、Phase-1 `bench_dense.csv`。

| 格式 | `cuBLASLt` (`4096`/`8192` cold TF) | `DeepGEMM nv_dev` (cold TF) | `FlashInfer` 最优 (cold TF) | `Humming` (含动量化, cold TF) | `CUTLASS 4.x` (cold/hot TF) |
|---|---:|---:|---:|---:|---:|
| **NVFP4** | 327.6 / 333.5 (hot 337.8) | 不支持 | 333.1 (`b12x`) / **348.0 (`cute-dsl`)** | 183.9 / 273.9 | 315.1 / 274.1 (hot 328.3) |
| **MXFP4** | 不支持 | 305.0 / **344.7** | **332.2 (`cudnn`†)** / 231.0 (`cudnn`†) | 195.4 / 303.1 | 313.6 / 290.8 (hot 329.7) |
| **W4A8 MX** | 不支持 | 169.9 / **176.1** | — | 145.9 / 162.7 | 163.5 / 109.4‡ (hot 113.1) |
| **MXFP8** | **168.1 / 165.0** | 156.2 / 158.7 | 164.3 (`cudnn`†) / 151.2 (`cudnn`†) | 103.2 / 154.2 | 161.6 / 110.3‡ |
| **FP8 PT** | **176.6 / 177.6** (hot 184.5) | 不支持 | — | — | — |
| **FP8 bw (UE8M0)** | 不支持 | **168.0 / 169.6** | — | — | — |
| **FP8 bw (FP32)** | 不支持 | **FAIL**（拒精确 FP32） | 95.8 / 97.1 (`cutlass`); 86.9 / 86.3 (`cutile`) | 76.5 / 58.5 (`MMA`) | **97.5 / 100.2** (hot 100.6) |

*† 已包裹 `flashinfer.autotune()`；注意 `mm_mxfp8 cutlass` 未调优 `sq_8192` 仅 `25.9 TF`，调优后 `98.4 TF`（仍因 L2 抖动大幅落后于 `cudnn 151.2 TF` / `DeepGEMM 158.7 TF` / `cuBLASLt 165.0 TF`）。*
*‡ `bench_cutlass_bs.cu` 使用 `PtrArray` 且默认 `max_swizzle_size=1`，在 `8192³`（`64+64 MiB > 32 MiB L2`）发生 L2 抖动（`2842 MHz, 95 W, throttle=none`）。*

- **36-SM 退化复现**（`gemm_fp8_nt_groupwise`，正确传入 `scale_major_mode="K"`）：
  - `allow_2048_4096 M=32`（在 188-SM allowlist 内）：`specialized` **`37.1 µs`** vs `cutlass` **`26.6 µs`（慢 `1.39×`！）**，精确复现 FlashInfer 文档记录的 36-SM 退化。
  - `allow_64_2048 M=16`（非 128 对齐）：`cutlass` 已在 0.7.8 中正确报错拒绝（`N must be a multiple of 128`），`specialized` `6.1 µs` vs `cutile` `12.3 µs`（两者 `rel_l2=0.00170`）。
  - *注*：若传入 `scale_major_mode="MN"`，显式 `backend="specialized"` 不会切换内核而是退回 PyTorch 反量化+matmul（`sq_8192` `7.3 TF`），属契约回退而非内核性能。

### 2.6 `QMMA.SF(0x7F)` 精度与吞吐微基准（`test_qmma_sf_unity.cu`）

对 SM120 三条 FP8 `m16n8k32` F32-accumulate 指令进行 SASS 验证、精度位宽探测与吞吐实测（[qmma_sf_unity.txt](qmma_sf_unity.txt)）：

| PTX 指令 | SASS 指令 | `2^k + 1`（`c` 累加） | `2^16 + 2^(16-k)`（点积内） | `ILP=4` 实测 | Phase-1 峰值（满占用） |
|---|---|---:|---:|---:|---:|
| `mma.sync...m16n8k32...f32` | `QMMA.16832.F32.E4M3.E4M3` | 23 bits | 23 bits | 98.05 TF (`19.25 ms`) | 105.1 TF |
| `mma.sync...kind::f8f6f4...f32` | `QMMA.16832.F32.E4M3.E4M3` | 23 bits | 23 bits | 98.07 TF (`19.25 ms`) | 105.1 TF |
| **`mma.sync...kind::mxf8f6f4.block_scale...ue8m0` (`0x7F`)** | **`QMMA.SF.16832.F32.E4M3.E4M3.E8`** | **23 bits** | **23 bits** | **160.37 TF (`11.77 ms`)** | **205.0 TF (`1.95×`)** |

> **全范围随机 `K=128`（4 步串联，131,072 个输出，覆盖含 subnormal 的全部非 NaN E4M3）对比**：`QMMA.SF(0x7F)` vs legacy `QMMA.16832.F32` → **`diff = 0 / 131,072`（`max_abs = 0.000e+00`，0-ULP 按位完全一致）**。
> **学术诚信声明**：以 `0x7F` 常量绕过 SM120 FP8 F32-acc 半速限制是**社区已知的微架构技巧**（`Humming` 在 `mxmma.cuh:36` 中亦定义了 `kSFOne = 0x7f` 用于无 scale 一侧，但未用于 FP32-scale `fp8_bw_128`）；我们**不**将其包装为原创发明，而将其视为*工程基础底座*（目前 `CUTLASS 4.x`、`FlashInfer 0.7.8`、`Triton 3.9.0`、`Humming` 均尚未将其应用于精确 FP32-scale DeepSeek Block FP8）。

---

## 3. `nsys` 实际 GPU Kernel 剖析（Cold L2，10 次迭代均值）

全部 17 组剖面均使用 `--capture-range=cudaProfilerApi` 采集，原始输出见 [nsys_summary.txt](nsys_summary.txt)（已剔除 `272–297 µs` 的 `FillFunctor<int>` 128 MiB L2 flush，**所有 17 组均无 `cudaStreamSynchronize` 或 `cudaMemcpyDtoH`**）。下表为每轮单次迭代的真实 Kernel 拆解（`µs`）：

### 3.1 `Qwen3-30B-A3B` 剖析（为什么 `b12x_w4a16` / `sm12x_nvfp4` 更快，`cudnn_frost` 慢在哪）

| 场景 / 后端 | 每次调用 Kernel 数 | 总 GPU (µs) | 路由 / Prep / Gather | 输入量化 | **FC1（GEMM1）** | 激活 / Requant | **FC2（GEMM2）** | Combine / Finalize | 其他（memset/fill/copy） | 非 GEMM 占比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`T=1 u` `b12x_w4a16`** | **1** | **64.58** | *fused* | *fused* | **64.58**（单 megakernel `W4A16FusedMoeKernel`） | *fused* | *fused* | *fused* | 0.0 | **~0%** |
| **`T=1 u` `frost_ll_mxfp4_mxfp8`** | **3** | **66.73** | *fused* | 3.68 | **39.30** (`mxfp8_fma_fc1`) | *fused* | **23.75** (`mxfp8_fma_fc2`) | *fused* | 0.0 | **5.5%** |
| **`T=1 u` `sm12x_nvfp4`** | **3** | **67.84** | 3.41 (`k_prep`) | *fused* | **42.51** (含 act+q1) | *fused* | **21.92** (含 finalize) | *fused* | 0.0 | **5.0%** |
| **`T=1 u` `cudnn_frost_nvfp4`** | 8 + 10 TMA encode | 79.17 | 8.33 (`route_small`+2×cnt) | 2.62 | **38.40** (`32x64x128`) | 1.92 (`requant`) | **22.99** (`swap_128x16x128`) | 2.74 | 2.17 (`Fill<float>`) | **22.5%** |
| **`T=1 u` `cutlass_nvfp4`** | 8 + 12 TMA encode | 93.08 | 6.16 (`sort`+`strides`) | 6.27 (`quant`+`expand`) | **71.25**（2× `GemmUniversal` 合计） | 3.11 (`doAct`) | *(见左)* | 4.05 | 2.24 (`Fill<float>`) | **23.5%** |
| **`T=1024 u` `sm12x_nvfp4`** | **3** | **912.23** | 60.68 (`k_prep`) | *fused* | **564.07** | *fused* | **287.48** | *fused* | 0.0 | **6.7%** |
| **`T=1024 u` `cudnn_frost_nvfp4`** | 10 + memset | 1099.43 | 38.59 (`gather`28.2+`prefix`+`hist`+cnt) | 19.37 | **592.47** (`64x64x128`) | 27.65 (`requant`) | **354.03** (`64x128x128`) | 64.29 | 2.93 | **13.9%** |
| **`T=1024 u` `cutlass_nvfp4`** | 11 + memset | 1135.7 | 26.37 (`prefix`+`strides`) | 41.07 (`quant`16.7+`expand`24.4) | **670.27** | 73.05 (`doAct`) | **318.91** | *(fused in FC2)* | 6.33 | **12.9%** |
| **`T=1024 topk` `cudnn_frost_nvfp4`** | 10 + memset | 480.2 | 34.54 | 18.25 | **232.37** (`64x64x128`) | 18.19 | **127.79** (`64x128x128`) | 46.31 | 2.76 | **25.0%** |
| **`T=1024 topk` `b12x_nvfp4`** | **1 + copy** | **982.98** | *fused* | *fused* | **981.24** (`MoEDynamicKernel`) | *fused* | *fused* | *fused* | 1.74 (copy) | **0.2%** |
| **`T=1024 skew` `b12x_nvfp4`** | **1 + copy** | **1504.13** | *fused* | *fused* | **1502.49** (`MoEDynamicKernel`) | *fused* | *fused* | *fused* | 1.64 (copy) | **0.1%** |

> **关键洞察**：
> - `T=1` 时，`cudnn_frost_nvfp4` 的纯 FC1（`38.40 µs`）其实比 `sm12x_nvfp4`（`42.51 µs`）更快；它总耗时落后 `11.3 µs` 全因为**未融合的 6 个小 kernel（`17.8 µs` = 22.5%）**。
> - `T=1024` 时，`sm12x_nvfp4`（`912.2 µs`）比 `cudnn_frost`（`1099.4 µs`）快 **`187 µs`**：一半来自省去 `gather`+`requant`+`finalize`（`-92 µs`），另一半来自 FC1+FC2 省去中间 `[8192,1536]` 与 `[8192,2048]` BF16 张量的 DRAM 往返（`-95 µs`）。
> - `b12x_nvfp4` 虽然是单 megakernel（`0.1–0.2%` 非 GEMM 开销），但在高 `m_i` 下内部小 tile 导致 `MoEDynamicKernel` 自身耗时飙升至 `981–1502 µs`！

### 3.2 `Mixtral-8x7B T=1024 uniform` 剖析（揭示 `sm12x_dsfp8` 与 `cudnn_frost_nvfp4` 的真实瓶颈）

| 后端 | 总 GPU (µs) | **FC1 (µs / % / TF)** | **FC2 (µs / % / TF)** | `requantize` (µs / %) | `quant` + `gather` + `finalize` + 其他 (µs / %) |
|---|---:|---:|---:|---:|---:|
| **`cudnn_frost_nvfp4`** | **2803.0** | **1670.1** (59.6% / `128x64x128`) | **895.3** (31.9% / `128x128x128`) | **145.9 (5.2%!)** | 91.7 (3.3%) |
| **`cudnn_frost_mxfp8`** | **4999.6** | **3184.3** (63.7% / 含融合 act+quant) | **1707.9** (34.2%) | **0.0 (已融合!)** | 107.4 (2.1%) |
| **`sm12x_dsfp8`** | **11966.9** | **9336.1 (78.0% / 仅 51.5 TF!!)** | **2593.7 (21.7% / 92.7 TF)** | *fused* | 37.1 (0.3%) |

> **抓到 `sm12x_dsfp8` 的双重铁证**：FC1 FLOPs 仅为 FC2 的 `2×`（`481` vs `240.5 GFLOP`），但 `sm12x_dsfp8` 的 FC1 耗时（`9336.1 µs`）却是 FC2（`2593.7 µs`）的 **`3.60×`**！FC2 已跑出 `92.7 TF`（达 legacy `105.1 TF` 的 `88.2%`），而 FC1 仅 **`51.5 TF`**——叠加了 **(a) `1.80×` FC1 tiling/epilogue 瓶颈** 与 **(b) `1.95×` legacy `QMMA.16832.F32` 限速**，导致 FC1 比 `cudnn_frost_mxfp8` 慢了整整 **`2.93×`**！

---

## 4. 坦诚的项目价值判断

> **核心问题：一个已经使用 vLLM / SGLang / FlashInfer 的开发者，为什么要使用我们的实现？我们究竟解决了哪个后端的什么问题？**

### 4.1 明确排除的方向（不要硬造轮子）

1. **Dense `NVFP4` / `MXFP4` / `MXFP8` / `FP8 PT` / `BF16` GEMM**：已被 `cuBLASLt`（`338 TF`）、`FlashInfer cute-dsl`（`348 TF`）、`DeepGEMM nv_dev`（`345 TF` MXFP4 / `176 TF` W4A8 / `170 TF` FP8 UE8M0）吃干抹净。
2. **`NVFP4 × NVFP4` 与 `MXFP4 × MXFP8` 的均匀访存受限 MoE / `T=1..4` Decode**：`b12x_w4a16` / `sm12x_nvfp4` / `frost_ll_mxfp4_mxfp8` / `cudnn_frost` 已达 `70–73%`（`T=1`）与 `90–95%`（`T=16..256`）实测 DRAM 带宽。即使把所有残余开销归零，`T=1` 最多再快 `1.3×`，`T=16` 最多 `1.07×`——没有独立开源库价值。
3. **纯框架接线 / 打包缺口**（应直接向上游提 PR，而非另起算子库）：
   - `vLLM` 未在 SM120 接入 `FlashInfer cudnn_frost_mxfp8` / `sm12x_nvfp4` / `frost_ll`（且非 GPT-OSS `MXFP4` 漏掉 `FLASHINFER_CUTLASS_MXFP4_MXFP8`）。
   - `DeepGEMM nv_dev` 未合入 `main` 且编译依赖 `libdw-dev`。
   - `cuTile` 在 CUDA 13.1 上因 `tileiras 13.2/13.3` 不可用。

### 4.2 真正值得做的 3 个内核级机会（按证据强度与真实价值排序）

| 排名 | 机会 | 解决的具体后端的具体缺陷 | 区分：已有技术 vs 原创工程/研究 | 实测支持的合理预期收益 | 主要风险 |
|---:|---|---|---|---|---|
| **#1** | **精确 FP32-Scale DeepSeek Block FP8（`1×128/128×128`）Dense + Fused MoE** | ① `CUTLASS 87b`/`Triton`/`Humming`/`SM12xFp8`/`SpecializedFp8Block` 均受限于半速 legacy `QMMA.16832.F32`（`105 TF`）；② `SM12xFp8` FC1 在高 `m_i` 暴跌至 `51.5 TF`；③ `SpecializedFp8Block` 硬编码 `188-SM` 与单一 shape；④ `DeepGEMM nv_dev` 硬拒绝精确 FP32 scale（强制有损 `UE8M0`） | **已有底座**：`QMMA.SF(0x7F)` 绕过半速限制（不宣称原创）+ TMA/warp-spec + `K=128` FP32 promotion。<br>**工程/研究创新**：双 Regime（`swap-AB` + `coop-128×128`）零回退融合 MoE 流水线 + 与 #2 结合的异构 Tile 调度；**可选探索** exponent-in-UE8M0 + mantissa-in-promotion 提升极端动态范围数值稳定性 | Dense: **`1.5–1.7×`** vs `CUTLASS 87b`（`~150–170 TF` vs `97–100 TF`），**`2.6×`** vs `Humming`；<br>计算受限 MoE（`Mixtral T=1024` / 长 prefill / 大 batch）: **`2.2–2.6×`** vs `SM12xFp8` 与 `Triton`（`~4.8–5.5 ms` vs `11.9–12.4 ms`）；<br>访存受限 MoE（`T=1..256`）: 持平 `SM12xFp8`（`94–95%` 带宽），无退化 | ① 纯 `T=1..16` decode 访存受限，**无加速**（仅 prefill/chunked-prefill/大 batch 收益显著）；② 上游可能合入 `SM12xFp8` 切 `MmaMXF8Op(0x7F)` PR（但目前仍为空白）；③ 生态中长期向 NVFP4/UE8M0 迁移（但存量 DeepSeek-V3/R1、Qwen3-FP8 权重仍为 FP32 scale） |
| **#2** | **路由感知异构 Tile 持久 Grouped GEMM（Heterogeneous-Tile + L2 协同调度）** | ① `Mixtral T=1024 skew` 上**所有**后端均因静态 `BM=128` 产生 `+21%–38%` 惩罚（`DeepGEMM` 降为静态 `BM=64/32` 反而令均匀吞吐从 `158.6` 跌至 `140.1/84.5 TF`）；② `Qwen3 topk_only`/`skew` 上 `sm12x`/`b12x` 因单 Regime 与仅按 `(T,H)` 调优崩塌 `2.0–2.8×`；③ 188-SM 调优内核在 36-SM 5060 Ti 退化 `1.39×` | **真正原创/研究级贡献**：单持久内核或轻量双桶在 bulk 用 `TM=128`、小专家与 `m_i%128` 尾块用 `TM=16/32/64`（如 `264 = 2×128 + 8`，尾块仅 pad 至 `TM=16` 而非 `128`），并**沿 N-tile 与父 bulk tile 协同排程以命中 32 MiB L2 权重**（以 `Mixtral` `H=4096, BN=128` 计，NVFP4 约 `288 KiB`、FP8 约 `512 KiB`，`× 36 SM = 10.4 / 18 MiB < 32 MiB`）+ 设备端分布感知调度（兼容 CUDA Graph、零 CPU sync）+ 跨 SM 数（36 vs 170/188）解析代价模型 | 倾斜计算受限场景下相对 `cudnn_frost`/`CUTLASS`/`DeepGEMM` 提升 **`1.15–1.25×`**（消除大部分 `+25%` 惩罚）；相对单 Regime `b12x`/`sm12x` 提升 **`2.0–2.8×`** | 当单专家 FC1 权重 `> L2`（Mixtral 单专家 FC1：NVFP4 `≈ 66 MB`、FP8 `≈ 117 MB`）且尾块调度脱离父 tile 时，L2 命中失败会吞噬收益——必须在 Phase-3 原型中用 L2/时间消融严格验证 |
| **#3** | **端到端融合 `MXFP4 × MXFP4`（W4A4）MoE** | `FlashInfer`/`vLLM`/`SGLang` 上无可用 CUDA 13.1 生产融合内核；`DeepGEMM nv_dev`（未合入 `main`）grouped 仅 `219.2 TF`（慢于纯 `CUTLASS` `1.37×`）；`Humming` 仅 `120.8 TF`（慢 `2.49×`）且未融合 | 融合 FC1+SwiGLU+动态 `MXFP4` 量化（补齐 `cudnn_frost` 缺失的 FP4 epilogue 写回，省 `5.2%`）+ FC2+finalize + 异构 Tile 调度 | 相对 `DeepGEMM nv_dev` grouped 快 **`~1.4–1.7×`**，相对 `Humming` 快 **`~2.5×`**；相对 `cudnn_frost_nvfp4` 均匀快 **`~5–8%`**（倾斜叠加 #2 后 `~20%`） | ① 真实模型（GPT-OSS、DeepSeek-V4）生产上更偏好 `MXFP4×MXFP8`（W4A8）以保精度；② CUDA 13.2+ 将解锁 `cuTile MXFP4`；③ 相比 #1，真实用户的即刻加速幅度（vs `NVFP4`）较小 |

> **向 RTX 5090 / RTX PRO 6000（170 / 188 SM, 1792 GB/s）的可扩展性**
> RTX 5060 Ti 为 `36 SM / 426.1 GB/s`（实测；标称 `448 GB/s`），`QMMA.SF` 拐点 `ridge ≈ 481`；RTX 5090 / PRO 6000（标称 `170 / 188 SM`，`1792 GB/s` 标称带宽）的 SM 增幅（`4.7–5.2×`）略高于带宽增幅（`4.0×` 标称），**进入计算受限区的拐点略升**（需要稍大的 batch 才会转为算力受限）；但一旦进入 prefill / 大 batch 计算受限区，**#1 的 `1.5–2.6×` 收益依然成立**，且更高的 SM 数会放大 **#2** 中尾块与倾斜路由导致的 wave 量化惩罚（因此 #2 的收益在大卡上同样成立甚至更突出）；所有调度均按 `sm_count` 与 `l2_bytes` 参数化，不硬编码 `36` 或 `188`。

### 4.3 给出的项目方向候选（供决策）

- **方案 A（强烈推荐）**：**SM120 精确 FP32-Scale DeepSeek Block FP8（`1×128/128×128`）+ 路由感知异构 Tile 持久 Grouped GEMM / Fused MoE 算子库（#1 + #2）**。先做精单一格式（Dense + Fused MoE + PyTorch/vLLM/FlashInfer 插件接口 + EP 兼容的 contiguous/masked API），以**清晰、不可辩驳的 `1.5–2.6×` 加速**为核心卖点，后期可直接租用 5090 跑真实 `Qwen3-FP8` / `DeepSeek-V3`（或 `Qwen3-30B-A3B-FP8`）端到端验证。
- **方案 B**：**SM120 `MXFP4 × MXFP4`（W4A4）端到端融合 MoE + 路由感知异构 Tile（#3 + #2）**。填补当前生态最大格式空白，适合赌 W4A4 MXFP4 普及度。
- **方案 C**：**双格式统一引擎（方案 A 作为 v1，待 v1 达标后再扩展 `MXFP4 W4A4` 作为 v2）**。共享同一套 TMA/warp-MMA/异构 Tile 持久内核框架，上限更高但开发周期更长；**严格分阶段，不并行摊大饼**。
- **方案 D（退出选项）**：**不建独立算子库**，转为直接向上游 vLLM/SGLang/FlashInfer 提交 SM120 接线 PR，或转向非 GEMM/MoE 方向（需另行立项调研）。

---

## 5. 方法论局限与实验披露

1. **桌面环境与频率抖动**：单卡同时驱动桌面显示，且部分长跑算例触发 `sw_pwr` 功耗墙（已在 Phase-1 记录）；所有实测均取多次重复中位数并同时保留 `cold`/`hot`。
2. **工具链混用**：系统 Toolkit 为 `13.1.115`（`tileiras 13.1.80`），而 venv 中为 `torch 2.15.0+cu132` 与 `flashinfer-jit-cache-sm120f 0.7.8+cu130`（AOT 预编译，已全部通过精度校验）。
3. **`DeepGEMM nv_dev` 编译**：宿主机未安装 `libdw-dev`，通过在 scratch 目录 `stub_inc/elfutils/libdwfl.h` 提供 25 行仅用于 `dlopen("libdw.so.1")` 栈回溯的前向声明完成编译（未修改任何系统文件与 DeepGEMM 计算代码）。
4. **`Humming` 初次 `INDEXED` 异常已剔除**：首轮 `03_bench_b12x_humming.py` 未将 `block_size_m` 同步给 `tuning_config`，导致 `T=1024` 出现虚假 `>426 GB/s` 带宽与 `fp8_bw_128 down` IMA；本报告**完全未使用**该批 `INDEXED` 数据，全部替换为带 `rel_l2` 校验的 `GROUPED_CONTIGUOUS` 结果（[humming_moe_verified.csv](humming_moe_verified.csv)）。
5. **未做 `ncu` 指令级硬件计数器**：因 `RmProfilingAdminOnly=1` 非 root 无法采集 `ncu`；进入正式实现前，建议开启 `NVreg_RestrictProfilingToAdminUsers=0` 或授权使用 `sudo ncu` 以获取精确 stall/L2/SMEM bank-conflict 指标。
6. **`Triton` 与 `DeepGEMM` `topk` 细节**：`triton_fp8_bw` 的 `e2e` 使用了未融合 PyTorch `F.silu` 与量化，因此表中同时给出纯 GEMM `g1+g2` 保持公平；`DeepGEMM` `qwen3_gup_T1024_topk` 仅测了 `align=32/64`（未测 `128`），故未将其列为与 CUTLASS `128` 的直接对比主指标。

### 关键复现脚本与数据目录
- 根目录：`spike_phase2`
- 关键脚本：`01_bench_fi_moe.py`、`02_bench_dense_fi.py`、`03_bench_b12x_humming.py`、`04_analyze_nsys.py`、`05_bench_cudagraph.py`、`08_bench_humming_moe_verified.py`、`09_bench_deepgemm_sm120.py`、`09b_deepgemm_exact.py`、`test_qmma_sf_unity.cu`
- 关键原始数据：[fi_moe_probe.csv](fi_moe_probe.csv)、[fi_moe_qwen3_tuned.csv](fi_moe_qwen3_tuned.csv)、[fi_moe_mixtral.csv](fi_moe_mixtral.csv)、[fi_moe_cudagraph.csv](fi_moe_cudagraph.csv)、[b12x_moe.csv](b12x_moe.csv)、[triton_fp8_moe.csv](triton_fp8_moe.csv)、[humming_moe_verified.csv](humming_moe_verified.csv)、[deepgemm_sm120.csv](deepgemm_sm120.csv)、[deepgemm_exact.txt](deepgemm_exact.txt)、[fi_dense.csv](fi_dense.csv)、[fi_dense_fair.txt](fi_dense_fair.txt)、[qmma_sf_unity.txt](qmma_sf_unity.txt)、[nsys_summary.txt](nsys_summary.txt)
