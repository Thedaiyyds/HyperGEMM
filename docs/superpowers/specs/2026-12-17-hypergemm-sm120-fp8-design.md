# HyperGEMM Design Spec（v1）：SM120 精确 FP32-Scale Block FP8 GEMM 与 Fused MoE

> **状态**：**已批准（v1.2）**（已通过独立 CUDA 内核审阅盲审，并同步纳入用户批准时的 3 项修订；正式副本提交至 `HyperGEMM/docs/superpowers/specs/2026-12-17-hypergemm-sm120-fp8-design.md`）。
> **前置依据**：[spike_phase1_report.md](../../experiments/phase1/report.md)、[spike_phase2_report.md](../../experiments/phase2/report.md)、`spike_prespec`。
> **许可证（自主选型）**：Apache-2.0（与 vLLM、FlashInfer、DeepGEMM、Humming 生态一致）。

---

## 1. 定位、目标与决策边界

### 1.1 为什么做这个项目
在 NVIDIA Blackwell 消费/工作站架构（**SM120 / SM121**，如 RTX 5060 Ti、RTX 5090、RTX PRO 6000 Blackwell、DGX Spark）上，运行**保留原始 FP32 Scale 语义**的 DeepSeek-style Block FP8（`E4M3FN`，激活 `1×128`、权重 `128×128`）模型（如 `Qwen3-30B-A3B-FP8`、`Qwen3-235B-A22B-FP8`、`DeepSeek-V3/R1-FP8`）存在两个尚未被现有生态同时解决的真实内核级缺口：
1. **指令吞吐限速**：所有支持精确 FP32 scale 的现有库（`CUTLASS 4.x 87b`、`FlashInfer SM12xFp8`、`SpecializedFp8Block`、`cuTile`、`Triton`、`Humming`）均使用半速 legacy `QMMA.16832.F32`（RTX 5060 Ti 实测上限 `105.1 TF`）；而 `DeepGEMM nv_dev`（`csrc/apis/gemm.hpp:124,245,349`）虽使用全速 `QMMA.SF`（实测上限 `205.0 TF`），却**硬拒绝精确 FP32 scale**，强制转为有损 `UE8M0`。
2. **MoE 倾斜路由与 L2/Regime 惩罚**：在 `zipf α=1.0` 倾斜路由下，现有静态 `BM=128` 后端（含 `cudnn_frost_mxfp8` 与 `DeepGEMM nv_dev`）产生 **`+17.8%` 至 `+39.1%`** 的实测延迟惩罚；同时 `FlashInfer SM12xFp8` 在 `Mixtral-8x7B` FC1 上因 `bm=64` 上限叠加无 L2 swizzle 退化至 `51.5 TF`（4 次整权重 DRAM 扫描）。

**HyperGEMM** 定位为一个**独立、轻量、生产级可接入 vLLM / FlashInfer 的 C++/CUDA 算子库**，专门填补上述缺口。

### 1.2 Goals / Non-Goals / Anti-Goals
- **Goals（v1 必达）**：
  1. 交付 4 个核心算子（Dense `NT` GEMM、Ragged Contiguous Grouped GEMM、Masked Grouped GEMM、端到端 Fused MoE），**严格保留精确 FP32 `1×128 / 128×128` scale 语义**。
  2. 基于 `QMMA.SF(0x7F)`（已有社区微架构技巧，作为工程底座）将计算受限区吞吐显著拉近 `DeepGEMM nv_dev`（`UE8M0`）水平，同时在访存受限的 Decode / 小 batch 区**不退化**于 `FlashInfer SM12xFp8`。
  3. 设计并**严格消融对比** 4 种路由感知调度策略（离线静态 / RaMP 式单配置运行时选择 / 双桶 CUDA-Graph 安全派发 / 单内核 L2 协同异构 Tile），保留实测最优方案。
  4. 提供 C++ API + `TORCH_LIBRARY`（`CUDA Graph` 与 `torch.compile` 兼容）+ 面向 `vLLM` 与 `FlashInfer` 的薄适配层、完整可复现 Benchmark/消融数据与复盘文档。
- **Non-Goals（v1 明确不做，不为其过度抽象）**：
  - `MXFP4 W4A4`、`NVFP4`、`W4A8 MX`、`MXFP8`（留作未来 v2 候选，v1 不引入多格式模板抽象层）。
  - `FP8 E5M2`、FP16 累加、反向传播 / 训练（`wgrad`/`dgrad`）。
  - `K % 128 != 0`、`N % 128 != 0` 或 `I % 128 != 0` 的非对齐形状（v1 直接 `TORCH_CHECK` 明确报错，不做静默回退）。
  - 分布式 All-to-All / NCCL / NVSHMEM 通信内核（仅提供 EP 兼容的 `local_expert_offset`、`-1` 掩码、`do_finalize=False` 与 Masked Grouped 接口）。
  - SM90 / SM100 兼容代码；运行时 `nvrtc`/`nvcc` JIT 编译器。
- **Anti-Goals（即使功能正确也视为失败）**：
  - 任何形式的有损 `UE8M0` 转换、静默权重重量化、或像 `SonicMoE` 那样修改 Top-K 路由结果的 token rounding/dropping。
  - 热路径上的 `cudaStreamSynchronize`、`cudaMemcpyDtoH` 或 `cudaMalloc`（破坏 CUDA Graph）。
  - 夸大原创性（将 `QMMA.SF(0x7F)` 或已有分桶调度包装为原创发明）、隐藏失败消融、或挑选弱基线/将 Mixtral 结果外推到 Qwen3。

### 1.3 硬件与环境约束
- **目标架构**：`compute_120f / sm_120f` 家族 AOT 二进制（CUDA `≥ 13.1`，本机已验证 `nvcc 13.1.115` 对 `mxf8f6f4.block_scale` 输出 `120f OK`，单份 SASS 覆盖 SM120 与 SM121；M1/M4 将实机复验 `sm_120f` 运行行为与 `gather4`）。若 `sm_120f` 遇指令集差异，回退至已实机验证的 `sm_120a`，并通过可选 CMake 参数 `-DHYPERGEMM_CUDA_ARCHS="120a;121a"` 保留 `sm_121a`（因本地无 SM121 真机，明确标注 `sm_121a` 仅编译验证、不宣称实机验证）。
- **硬件微架构硬约束**：SM120 无 `TMEM`/`tcgen05`，使用 warp 级 `m16n8k32` `mma.sync`；每 SM `101,376 B`（`99 KiB`）opt-in SMEM；每 SM `65,536` 个 32-bit 寄存器（单线程上限 `255`）；`warpgroup_reg_alloc/dealloc` 按 4-warp（128 线程）warpgroup 粒度生效（步长 8 寄存器）。
- **禁止硬编码 SM 数与 L2 大小**：运行时通过 `cudaDeviceGetAttribute` 读取 `sm_count` 与 `l2_bytes` 参数化所有持久化 grid 与 L2 swizzle 参数（本地 RTX 5060 Ti：`36 SM / 32 MiB / 14.51 GiB` 可用显存；目标大卡：RTX 5090 `170 SM`、RTX PRO 6000 `188 SM / 96 GB`）。
- **工具链与双目标解耦构建（自主选型）**：本机为 `CUDA 13.1.115`、`Driver 595.112.07`（API `13.2`）、`g++ 15.2.0`、`ncu 2025.4.1.0`、`nsys`，现有 `spike_phase2/.venv` 为 Python `3.12` + `torch 2.15.0+cu132`（不含 `nvcc 13.2`）。为消除 `nvcc 13.1` 与 `torch+cu132` 次版本检查冲突并避免 `sudo` 升级 CUDA，采用**两目标解耦**：
  1. `libhypergemm.a`：纯 C++17 + CUDA 静态库，**零 `libtorch` 依赖**，由 `/usr/local/cuda-13.1/bin/nvcc` 编译，链接 `libcudart.so.13`（CUDA 13.1/13.2 在 Driver API 13.2 下次版本 ABI 兼容）。
  2. `_C.so`：`torch_ops.cpp` 由 `g++` 针对当前环境的 `libtorch` 编译并链接 `libhypergemm.a`。M5 通过 `scikit-build-core` 源码包/wheel 针对目标环境 `torch` 构建（PyTorch Stable ABI 留待 v2）。
  3. 适配目标钉死 **`vLLM` commit `8d681637ea60`**（Phase-2 审计快照）与 **`FlashInfer 0.7.8`**。`ncu` 需 `RmProfilingAdminOnly=0` 或 `sudo`（由用户执行）。

### 1.4 决策归属表（区分用户锁定 vs 自主技术选型）
| 决策项 | 归属 | 结论 |
|---|---|---|
| 主方向：方案 A（精确 FP32 Block FP8 + 路由感知 MoE），v1 排除 `MXFP4` | **用户锁定** | 仅在关键假设证伪时重新立项 |
| 实现路线：路线 4a（CUDA C++ + Inline PTX + 最小 CuTe/CUTLASS 叶子头文件 + 小集合 AOT + C++ Dispatcher） | **用户锁定** | 见 §2 |
| 数值语义：保留精确 FP32 scale，不转 UE8M0 | **用户锁定** | 见 §4 |
| 许可证、仓库目录结构、`TORCH_LIBRARY` 命名与 API 签名 | 自主选型 | Apache-2.0，见 §5 & §7 |
| 最小叶子头文件复用清单（仅 `barrier.h`、`reg_reconfig.h`、`bfloat16.h`、`copy_sm90_desc.hpp`、`copy_sm90_tma.hpp`） | 自主选型 | 钉死 CUTLASS `39443ce4b67b`，不引入 `GemmUniversal` |
| 主循环/Tile/Stage/FC1/Scheduler 最终优胜配置 | **实验驱动（M1–M4）** | 通过消融 + `ncu` 决定，不拍脑袋写死 |
| E2E 全模型云端租卡时机与规格 | **需用户二次确认** | 见 §3.4，预计 RTX PRO 6000 96 GB（或 `2× 5090`），M5 前不付费 |

---

## 2. 候选路线对比与选型理由

- **方向候选**（详见 Phase-2 报告 `§4.3`）：**A（已选）**精确 FP32 Block FP8 + 路由感知 MoE；B `MXFP4 W4A4`（相对已有 `NVFP4` 均匀提升仅 ~5–8%，且受 CUDA 13.2+ `cuTile` 冲击）；C 双格式引擎（周期长，容易在 v1 过度抽象）；D 仅提上游 PR（放弃独立算子库与异构调度研究）。
- **核心 Kernel 实现路线**：
  - **纯 CUDA C++ + Inline PTX（零 CUTLASS）**：控制力最强，但需重复手写 `mbarrier`/TMA descriptor 样板。
  - **完整 CUTLASS 4.x（`GemmUniversal`/`PtrArray`）**：`TileShape` 焊死在编译期模板中，编译慢，做异构 Tile 与 MoE 单 pass 融合阻力极大（Phase-2 `nsys` 显示 `cutlass_nvfp4` 仍需 8–11 个独立 kernel + 12 次 TMA encode）。
  - **CuTe DSL（Python）**：原型快，但强耦合闭源/高频变动的 `nvidia-cutlass-dsl` wheel，且 Phase-2 实测 eager Python 派发税脆弱（`sm12x_dsfp8` `T=1` hot `397.6 µs` vs CG `104.0 µs`），不利于独立 C++ 库发布与 `ncu` SASS 映射。
  - **路线 4a（已选）**：精简 CUDA C++ + Inline PTX + 最小 CUTLASS/CuTe 叶子头文件（与 `DeepGEMM` SM120 `sm120_fp8_fp4_gemm_1d1d.cuh` 同款极简风格）+ **小集合 AOT 编译**（约 8–14 个 kernel 实例，总编译 ~15–40 s，零冷启动 JIT，零 `libdw`/`nvrtc` 运行时依赖）+ `TORCH_LIBRARY` C++ 派发层（数 `µs` 派发开销）。

---

## 3. 前置实证与已有技术边界（严格区分实测与假设）

### 3.1 已有技术调研与诚实的技术增量界定

| 已有工作 / 来源 | 已解决什么 | 局限 / 与我们的差异 | 我们是否宣称原创 |
|---|---|---|---|
| **Humming** (`vllm-project/humming`, `0.1.21.post1`, `mxmma.cuh:36-37,134-143`, `config.py:268-270`) & SM120 社区 | 定义 `kSFOne = 0x7f` / `kSFOneWord = 0x7f7f7f7f`，在 SM12x 上将 per-tensor/per-channel FP8 送入 `MmaType.MXMMA`（`QMMA.SF`）以绕过半速限制 | 未用于精确 FP32-scale `1×128 / 128×128` DeepSeek Block FP8（退化为 legacy `MmaType.MMA`） | **否**（明确注明来源，作为工程底座） |
| **DeepGEMM `nv_dev`** (`7292e7bd`, PR #324) | SM120 `169.6 TF` Dense、`141–162 TF` Grouped GEMM；`384 thr` (`40r/232r`)、`B128/B64` swizzle、`1D` M-group L2 swizzle、contiguous/masked 调度 | `gemm.hpp:124,245,349` 硬拒绝精确 FP32 scale（强制 `UE8M0`）；严格固定 `BLOCK_M`；未合入 `main`；`zipf_1.0` 惩罚高达 `+32.5%–39.1%`；非融合 MoE | 否（底座借鉴，增量在精确 FP32 + 异构调度 + 融合 MoE） |
| **FlashInfer 0.7.8 `SM12xFp8`** | 精确 FP32 scale 3-kernel 融合 MoE（TMA gather4、无 scatter、fused SwiGLU+quant、FC2 atomic scatter-add），`Qwen3-30B T=256` 达 `401.6 GB/s` | 使用半速 legacy `MmaFP8Op`（上限 `82–90 TF`）；**源码级根因已确认**：FC1 限死 `bm≤64`（`kernel_moe_fp8_fc1_act_q1.py:917` `atoms_m==1`）且 `MoeTileScheduler`（`moe_scheduler.py:458`）**无 L2 swizzle**，在 `Mixtral`（单专家 FC1 `112 MiB > 32 MiB L2`）上 4 次全量扫 DRAM（`3.758 GB / 408.6 GB/s = 9.20 ms` ≈ 实测 `9.336 ms` / `51.5 TF`）；`ab_stage=2`、K-loop 未 prefetch、`sC` 双读；`supports_expert_parallelism=False` | 增量：全速 `QMMA.SF(0x7F)` + L2 swizzle 根治 FC1 抖动 + 单 pass epilogue + EP 支持 |
| **CUTLASS 4.x `87b`** (`39443ce4`) | SM120 精确 FP32 `blockwise` Dense/PtrArray、`PersistentTileSchedulerSm90Group` | 使用 unscaled `kind::f8f6f4`（半速 `97–100 TF`）；固定 `TileShape`；非融合；跨专家更新 TMA tensormap | 否 |
| **SonicMoE** (`arXiv:2512.14080v2`, 2025/2026) | IO-aware MoE + **tile-aware token rounding** | 改写路由 token 数以消除 padding（**改变数学/路由语义**） | 差异：我们严格保留精确 Top-K 语义 |
| **RaMP** (`arXiv:2604.26039v2`, Apr 2026) | **Runtime-aware polymorphic megakernel**：用 GPU 代价模型按路由直方图为**整层**选 1 个 tile 配置（较离线 autotune 快最高 `1.45×`） | 单次调用内仍对所有专家使用**同一个** tile 配置 | **否**（将 RaMP 式策略实现为 `S1` 消融基线） |
| **Muse Spark / `lxe/inference-optimization`**（SM90a H200, 2026） | `per-expert-token-tile-selection`、`token-count-bucketed-expert-kernels`、remainder 独立第二次 launch、`heaviest-first-atomic-work-queue` | 面向 SM90a `wgmma`；remainder 走**独立第二次 launch**，在 SM120 小 L2（`32 MiB < 112 MiB`）下会驱逐父 bulk tile 权重 | **否**（将双桶实现为 `S2` 消融基线） |
| **Stream-K**（ASPLOS'23）/ **MegaBlocks**（MLSys'23）/ **ScatterMoE** / **QuACK** | 固定 tile 下的 K 维负载均衡 / 块稀疏 / 变长 ragged MoE | 不消除 `m_i % BM` 造成的 M-tile 填充浪费 | 否 |

> **我们的真实增量假设（不提前宣称“已证实”）**：
> 1. **工程集成增量**：在 SM120 上首次将精确 FP32-scale `QMMA.SF(0x7F)` 与零 scatter TMA gather4、L2 swizzle（根治 FC1 权重抖动）、单 pass 寄存器归约 FP8 量化及 EP 兼容接口整合进轻量化 AOT C++ 融合 MoE 库。
> 2. **算法探索增量**：在 SM120 小 L2 约束下，将 **单内核内 `(expert, n_tile)` L2 协同的异构 Tile 调度（`S3`）** 与 **RaMP 式整层单配置选择（`S1`）**、**双桶派发（`S2`）**、**静态配置（`S0`）** 同台消融；最终**谁快且简单就交付谁**，负结果如实公开。

### 3.2 四模型基线实测结果（RTX 5060 Ti，Cold L2，**已实测**）

数据源：[multimodel_fp8.csv](../../experiments/prespec/multimodel_fp8.csv)、[qwen3_235b_sm12x.csv](../../experiments/prespec/qwen3_235b_sm12x.csv)。`128 MiB` L2 flush，单位 `µs (TF)`。`dsv3_ep8` 为 `E_local=32, k=2`（`M_tot=2T`，对应 `EP=8` 全局 `T_global=2T`）。

| 模型（`E, k, H, I` / 单层 FP8 / 单专家 FC1） | 场景（`T, dist`, 平均 `M_i`, `pad128%`） | Regime（按 `205 TF` 拐点 `M_i≈241`） | `sm12x_dsfp8` (FP32, e2e) | `triton_fp8_bw` (FP32, **仅 g1+g2**) | `cudnn_frost_mxfp8` (UE8M0, e2e 参考) | `DeepGEMM nv_dev` (UE8M0, **仅 g1+g2**) |
|---|---|---|---:|---:|---:|---:|
| **`Qwen3-30B-A3B`**<br>`128, 8, 2048, 768`<br>`0.60 GB` / `3.1 MB` | `T=256 unif` (`16`) | 访存受限 | **1509.6** (`401.6 GB/s`) | — | 1595.4 (`391.7 GB/s`) | — |
| | `T=1024 unif` (`64`, `100%`) | 访存受限 | **1606.7** (`381.2 GB/s`) | 1627.1 (47.5) | 1813.5 (42.6) | 1803.3 (42.9, `a64`) |
| | `T=1024 zipf1.0` (`64`, `147%`) | 混合（`max=1024, med=24`） | 1998.3 (38.7) | **1881.1** (41.1) | 2047.0 (37.8) | 2056.2 (37.6, `a64`) |
| | `T=1024 topk` (`actE=8, m=1024`) | 计算受限 | 1007.6 (76.7) | 845.8 (91.4) | 915.8 (84.4) | **640.1 (120.8, `a128`)** |
| | `T=4096 unif` (`256`, `0%`) | 计算受限 | 3767.3 (82.1) | 3444.7 (89.8) | 2969.6 (104.1) | **2609.7 (118.5, `a128`)** |
| | `T=4096 zipf1.0` (`256`, `23.4%`) | 计算+倾斜 | 4495.7 (68.8, +19.3%) | 3938.3 (78.5) | 3582.0 (86.3, +20.6%) | **3322.9 (93.1, +27.3%, `a64`)** |
| | `T=8192 unif` (`512`, `0%`) | 强计算受限 | 7516.5 (82.3) | 6847.5 (90.3) | 5602.7 (110.4) | **4381.7 (141.2, `a128`)** |
| | `T=8192 zipf1.0` (`512`, `11.7%`) | 强计算+倾斜 | 8230.9 (75.1, +9.5%) | 7222.3 (85.6) | 6044.7 (102.3, +7.9%) | **5163.1 (119.8, +17.8%, `a128`)** |
| **`Qwen3-235B-A22B`**<br>`128, 8, 4096, 1536`<br>`2.42 GB` / `12.6 MB` | `T=1024 unif` (`64`, `100%`) | 访存受限 | 6386.7 (48.4) | **6077.4** (50.9) | 6642.3 (46.6) | 6839.3 (45.2, `a64`) |
| | `T=4096 unif` (`256`, `0%`) | 计算受限 | 13811.7 (89.6) | 13564.9 (91.2) | 9840.0 (125.7) | **8521.7 (145.2, `a128`)** |
| | `T=4096 zipf1.0` (`256`, `23.4%`) | 计算+倾斜 | 17582.1 (70.4, +27.3%) | 15460.4 (80.0) | 12591.1 (98.2, +28.0%) | **11853.8 (104.4, +39.1%, `a128`)** |
| **`DeepSeek-V3 EP=8`**<br>`32, 2, 7168, 2048`<br>`1.41 GB` / `29.4 MB` | `T=512 unif` (`32`) | 访存受限 | **3564.5** (`399.6 GB/s`) | — | 3673.1 (`399.7 GB/s`) | — |
| | `T=2048 unif` (`128`, `0%`) | 过渡区（`legacy` 算力受限） | 5532.0 (65.2) | **4063.2** (88.8) | 4245.5 (85.0) | 4229.1 (85.3, `a64`) |
| | `T=4096 unif` (`256`, `0%`) | 计算受限 | 9332.7 (77.3) | 8198.1 (88.0) | 5782.9 (124.8) | **4839.5 (149.1, `a128`)** |
| | `T=4096 zipf1.0` (`256`, `20.3%`) | 计算+倾斜 | 10324.3 (69.9, +10.6%) | 9231.4 (78.2) | 7223.3 (99.9, +24.9%) | **6410.2 (112.6, +32.5%, `a128`)** |
| | `T=8192 unif` (`512`, `0%`) | 强计算受限 | 17396.7 (83.0) | 16156.7 (89.3) | 11220.0 (128.6) | **8947.7 (161.3, `a128`)** |
| **`Mixtral-8x7B`**<br>`8, 2, 4096, 14336`<br>`1.41 GB` / `117.5 MB` | `T=1024 unif` (`256`, `0%`) | 计算受限 | 12808.7 (56.3) | 8411.1 (85.8) | 5115.9 (141.0) | **5067.8 (142.4, `a128`)** |
| | `T=2048 unif` (`512`, `0%`) | 强计算受限 | 25606.5 (56.4) | 16801.8 (85.9) | 9726.3 (148.4) | **8924.2 (161.7, `a128`)** |
| | `T=2048 zipf1.0` (`512`, `6.2%`) | 强计算+倾斜 | 25176.4 (57.3) | 17793.0 (81.1) | 10356.1 (139.4, +6.5%) | **9856.0 (146.4, +10.4%, `a128`)** |

> **关键新发现（修正了 Mixtral 单一视角）**：
> - `sm12x_dsfp8` 在 `Qwen3-30B`、`Qwen3-235B`、`DeepSeek-V3 EP=8` 上**没有**跌到 `56 TF`（因为三者单专家 FC1 权重 `3.1 / 12.6 / 29.4 MB < 32 MiB L2`，能留在 L2），而是停在 `82–90 TF`（受限于半速 legacy `QMMA`）；`56 TF` 仅发生在 `Mixtral`（`117.5 MB > L2`）。
> - 在 `Qwen3-235B T=4096` 与 `DeepSeek-V3 EP=8 T=4096` 的 `zipf_1.0` 下，`DeepGEMM` 的倾斜惩罚（**`+39.1%` / `+32.5%`**）是纯 `pad128` 膨胀（`+23.4%` / `+20.3%`）的 **`1.6×`**，说明除 padding 外还存在显著的 L2/wave 量化开销。
> - 在 `Qwen3-30B T=8192` 与 `DeepSeek-V3 EP=8 T=8192` 上，**连 `cudnn_frost_mxfp8` 本身**也比纯 `DeepGEMM` 慢 **`1.28×` / `1.25×`**（`110.4` vs `141.2 TF`；`128.6` vs `161.3 TF`），融合 epilogue 同样存在显著空间。
> - **真实公开路由 trace 校准**：已拉取 Apache-2.0 数据集 `carlosfelipe/moe-anywhere-routing-traces`（`InternScience/Sage-A1.5`, Qwen3.6-35B-A3B 微调, `E=256, k=8`, 40 层 `code` 任务，`real_trace_e3.tsv`），实测各层倾斜度 `L00` `zipf α≈0.41`（`actE=233/256`, `max/mean=5.5×`）至 **`L15` `zipf α≈1.37`（`actE=127/256`, 50% 零 token 专家, `max/mean=19.7×`）**，验证了我们 `uniform` + `zipf α∈{0.5, 1.0, 1.3}` + `topk_only` 覆盖范围的真实性。正式评测还将引入 `e1-sage-a1.5.parquet`（16 MB）高 `T` 批次，并在云端租卡后采集 `Qwen3-30B-A3B-FP8` 自身真实路由 trace。

### 3.3 待验证性能假设与门控（**严禁视为已达成，严禁连乘**）

> **门控执行原则（用户修订）**：下表门控为**阶段性验收与优化牵引门槛，而非首次未达标即终止开发的停止条件**。未达标时自主开展 Profiling、瓶颈定位与多轮优化迭代；仅在充分实验后证实核心技术路线不可行或需改变核心目标时，才向用户汇报并请求决策。已确立的数值精度容限**严禁**为通过测试或追求性能而自行放宽。

| 场景 | 基线（实测） | **待验证目标假设**（仅代表成功门槛） | **验收 / 优化迭代门控**（均为 **Cold L2 `128 MiB` flush**、**`BF16` 输出**，除非另注） |
|---|---|---|---|
| **M1 Dense FP8** `4096³ / 8192³` | `CUTLASS 87b` `97.5 / 100.2 TF`（`DeepGEMM UE8M0` `168–170 TF`） | **`145–168 TF`**（`~1.45–1.68×` vs `CUTLASS 87b`） | **G1**：`a_scale` `"K"`/`"MN"` 均需达标：`8192³ ≥ 135 TF` **且** `4096³ ≥ 130 TF`（`FP32` 输出仅校验精度并记录延迟，不设性能门控）；未达标则触发自主多轮 Profiling 与优化；仅在充分实验证实路线不可行时升级 |
| **M2 Grouped GEMM**（静态 `BM`） | `Triton` `86–90 TF`；`CUTLASS 87b` `96.9 TF`；`DeepGEMM UE8M0` `141–161 TF` | 逼近 `DeepGEMM UE8M0` 均匀吞吐（`85–95%`） | **G2**：`contiguous` `g1+g2`：`Qwen3-30B T=8192 unif ≥ 115 TF`、`DSV3-EP8 T=8192 unif ≥ 130 TF`、`Mixtral T=1024 unif gup ≥ 125 TF`；`masked` 在 M2 做精度与 CUDA Graph 门控，等效活跃行下延迟 `≤ 1.10× contiguous` |
| **M3 调度器消融**（`S0/S1/S2/S3`） | `S0` 离线静态 `BM`（`zipf_1.0` 惩罚 `+18%–39%`） | 倾斜惩罚压至 `+8%–18%`（较 `S0` 快 `~1.10–1.22×`） | **G3**：按倾斜套件 `{Qwen3-30B T=4096/8192, Qwen3-235B T=4096, DSV3-EP8 T=4096, Mixtral T=1024/2048 zipf_1.0 + Sage-A1.5}` 的 `g1+g2` **几何平均加速比**裁决，且任一 `uniform` 点退化 `≤ 3%`（几何均值 `≤ 1.01×`）：`S3` 仅在优于 `max(S1,S2) ≥ 3%` 时保留；`S2` 需优于 `S1 ≥ 2%`；`S1` 需优于 `S0 ≥ 2%`；否则舍弃更复杂策略并归档负结果 |
| **M4 `Qwen3-30B-A3B`** `T=4096..8192 unif` | `sm12x_dsfp8` `82.1–82.3 TF`；`cudnn_frost` `104–110 TF` | **`115–140 TF` e2e**（`~1.4–1.7×` vs `sm12x_dsfp8`） | **G4a**：`T=8192 unif` `< 110 TF` |
| **M4 `Qwen3-235B` / `DSV3 EP=8`** `T=4096..8192 unif` | `sm12x_dsfp8` `77–90 TF`；`cudnn_frost` `125–129 TF` | **`130–155 TF` e2e**（`~1.5–1.9×` vs `sm12x_dsfp8`） | **G4b**：`< 120 TF` |
| **M4 `Mixtral-8x7B`** `T=1024..2048 unif` | `sm12x_dsfp8` `56.4 TF`；`triton g1+g2` `85.9 TF` | **`135–155 TF` e2e**（`~2.4–2.7×` vs `sm12x_dsfp8`，`~1.6–1.8×` vs `triton`） | **G4c**：`< 125 TF` |
| **M4 严格访存受限区**（`M_i < 128` 均匀） | `sm12x_dsfp8`（`Qwen3-30B` `T=1/4/16` **CG cold** `114.7/398.3/1490.9 µs`） | 持平（目标 `≤ 1.05×` `sm12x_dsfp8`） | **G4d**：`T ∈ {1,4,16}` 在 **CUDA Graph cold** 下评测，`T ∈ {64,256,1024}` 在 eager/CG cold 下评测；覆盖 `Qwen3-30B T∈{1,4,16,64,256,1024}`、`Qwen3-235B T∈{16,256,1024}`、`DSV3-EP8 T∈{16,512}`（**排除** `Mixtral T=1024` 与 `DSV3-EP8 T=2048` 过渡/计算区）。`T ≥ 4` 要求 `≤ 1.10×`，`T=1` 要求 `≤ 1.15×`（`Qwen3-30B ≤ 131.9 µs`；仅当 3-kernel 流水线不达标时再引入专用单 megakernel decode） |

### 3.4 真实模型显存与端到端硬件选型
从 HuggingFace `Qwen/Qwen3-30B-A3B-FP8` 官方 `config.json` 与 `model.safetensors.index.json` 核实（[qwen3_30b_fp8_config.json](../../experiments/prespec/qwen3_30b_fp8_config.json)、[vram_tile_model.txt](../../experiments/prespec/vram_tile_model.txt)）：
- `quant_method: "fp8"`, `fmt: "e4m3"`, `weight_block_size: [128, 128]`, `activation_scheme: "dynamic"`, **`tie_word_embeddings: false`**（`lm_head` + `embed_tokens` + 48 层 `mlp.gate` + 96 个 norm 保持 BF16）。
- **官方权重总大小**：`32,444,792,832 B` = **`30.217 GiB`**；BF16 KV Cache `96.0 KiB/tok`（`48 × 2 × 4 × 128 × 2 B`）。
- 计入 `1.8–3.0 GiB` CUDA context / vLLM workspace / CUDA Graph 后，**总显存需求 `32.11–33.31 GiB`（`ctx=1K`）至 `35.77–36.97 GiB`（`ctx=40K`）**。
- **结论**：**单张 RTX 5090（`32 GB ≈ 31.8 GiB`）不足以可靠运行完整端到端 `Qwen3-30B-A3B-FP8`**。M5 阶段若执行全模型端到端验证，目标设备为 **单卡 RTX PRO 6000 Blackwell 96 GB**（`188 SM`，同时也直接验证大 SM 数可扩展性）或 `2× RTX 5090`（TP=2/EP=2）。（本地 5060 Ti 用于全套 M0–M4 单层/Dense/Grouped 研发与 `ncu` 剖析；`DeepSeek-V3` 仅以单层 `EP=8`/`EP=4` 或 FC1/FC2 分开测试。）

---

## 4. 数值计算契约

### 4.1 精确数学语义
- **Blockwise FP8 GEMM**（`D = A @ B^T`，`A ∈ E4M3FN^{M×K}`，`B ∈ E4M3FN^{N×K}`，`S_A ∈ FP32^{M×(K/128)}`，`S_B ∈ FP32^{(N/128)×(K/128)}`）：
  $$D_{i,j} = \sum_{b=0}^{K/128 - 1} \left( \sum_{r=0}^{127} \mathrm{fp32}(A_{i, 128b+r}) \cdot \mathrm{fp32}(B_{j, 128b+r}) \right) \cdot S_A(i, b) \cdot S_B(\lfloor j/128 \rfloor, b)$$
  其中 $S_A, S_B$ 保持原始 `float32`，**不做 `UE8M0` 取整**。
- **动态激活量化**（`1×128`，BF16 → FP8）：对每个 `(i, b)` 128 元素块，令 $\mathrm{denom} = \max(\max_r |x_r|, \varepsilon \cdot 448.0)$（默认 $\varepsilon = 10^{-12}$），写回 FP32 $s = \mathrm{denom} / 448.0$，并以倒数乘法 $q_r = \mathrm{rne\_e4m3fn}(\mathrm{clamp}(x_r \cdot (448.0 / \mathrm{denom}), -448, 448))$（与 §6.2 epilogue 实现逐字一致；相对 `x / (amax / 448.0)` 允许 `≤ 0.1%` 1-ULP 边界翻转，全零行精确产出 $q=0, s=\varepsilon$）。
- **SwiGLU**：$\mathrm{silu}(g) \cdot u = \frac{g}{1 + e^{-g}} \cdot u$，在 FP32 中计算（默认使用精确 `expf`，`__expf` 仅作为显式消融/可选编译开关）。
- **MoE 路由与 `apply_router_weight_on_input`**：严格按调用方提供的 `topk_ids` 与 `topk_weights` 执行，不重排/丢弃/取整 token 数。对齐 vLLM `cutlass_moe.py:612`，**`apply_router_weight_on_input=True` 仅支持 `top_k == 1`**（`top_k > 1` 时 `TORCH_CHECK` 报错，以免破坏单 `[T, H]` `a1_q` 的 `gather4` 复用）：当输入为 `bfloat16` 时在 `1×128` 量化前于 FP32 乘以 `topk_weights[t, 0]`；当输入为预量化 `e4m3fn` 时，约定调用方传入**未加权** `a1_q`/`a1_scale`，由 FC1 在 `K=128` promotion 阶段乘以 `topk_weights[t, 0]`（数学等价，避免二次量化或静默双乘）；两种情形下 FC2 epilogue 均跳过权重乘法。

### 4.2 `QMMA.SF(0x7F)` 扩展数值审计结果（**已实测**）
[test_qmma_sf_extended.cu](../../experiments/prespec/test_qmma_sf_extended.cu)（SASS 确认发射 `QMMA.SF.16832.F32.E4M3.E4M3.E8` 与 `QMMA.16832.F32.E4M3.E4M3`，输出见 [qmma_sf_extended.txt](../../experiments/prespec/qmma_sf_extended.txt)）：
- **19 组共 `172,032` 个 FP32 输出**覆盖 `K ∈ {128, 256, 512, 2048, 4096, 7168}`、高斯 LLM、50× 离群值、全合法 E4M3 位模式、全 subnormal（`2^-9`）、全 `±448`、`+448×448` 与 `-448×448` 同 `K=32` 块抵消 + subnormal、极端 FP32 scale（`1e-20..1e+14`）及 `NaN`（`0x7F`/`0xFF`）+ `-0.0`。
- **相对 legacy `QMMA.16832.F32`**：全部 19 组 **`bit_diffs = 0, val_diffs = 0, max_ulp = 0, nan_mismatch = 0`**（连 `mix_448_sub_cancel` 上相对 FP64 的 `relL2 = 0.4850` 也按位完全一致，说明共享同一 23-bit 内部截断/对齐数据通路）。
- **相对 FP64 精确参考**：`gauss_llm` `relL2 = 3.81e-8`（`K=128`）至 `1.38e-7`（`K=7168`）；`outlier_50x` `1.12e-7` 至 `1.79e-7`；`all_subnormal` 与 `near_max_448` 均为 `0.000e+00`。
- **Exponent-split 评估**：将 `sa, sb` 指数拆入 `UE8M0` 在全部 19 组上与纯 `0x7F` 精度一致但引入额外指令；仅在 `sa * sb < 1.4e-45` 或 `> 3.4e38` 时有意义（远超 LLM 尺度 `1e-5..1e-1`）。v1 仅采用纯 `0x7F`，并在契约中声明 `sa * sb` 需处于 FP32 正常数范围（若遇极端 `sa=1e-25, sb=1e-25` 场景可在未来改写为 `(acc * sb) * sa`）。

### 4.3 区分按位一致性与数值误差容限
1. **按位一致（0-ULP）**：**仅**在“确定性、相同 `K=128` 归约顺序、无 Split-K、无 `atomicAdd`、FP32 输出”的前提下，保证与同序 legacy `QMMA.16832.F32` 参考 kernel 按位一致；**不**保证与 FP64、Split-K 或非确定性 `atomicAdd` 按位一致。
2. **CI / 单元测试通过门槛**：
   - 预量化 FP8 Dense/Grouped GEMM（FP32 输出）vs FP64 参考（非刻意抵消分布）：`rel_l2 ≤ 1e-5`, `cos_sim ≥ 0.999999`；vs 同序 legacy `QMMA` 单元测试：`0-ULP`。
   - 预量化 FP8 Dense/Grouped GEMM（BF16 输出）vs FP64 参考：`rel_l2 ≤ 3e-3`, `cos_sim ≥ 0.99999`（`0` 个非预期 `NaN/Inf`）。
   - **端到端 Fused MoE（`deterministic=True` / `reduction_mode="fp32"`，**v1 默认严格正确性路径**，FP32 `top_k` 归约后转 BF16）** vs 同量化语义 FP32 参考：`rel_l2 ≤ 5e-3`, `cos_sim ≥ 0.9999`。
   - **端到端 Fused MoE（`deterministic=False` / `reduction_mode="bf16_atomic"`，**显式 opt-in 快速路径**，`BF16x2` `atomicAdd`）**：因 `top_k=8` 下连续 7 次 BF16 舍入固有误差已达 `~3.2–3.8e-3`（温和抵消时可超 `5e-3`），设独立容限：vs 同量化语义 FP32 参考 **`rel_l2 ≤ 1.2e-2`, `cos_sim ≥ 0.9995`**（`top_k ≤ 8`），**且** vs 同量化语义 BF16 顺序累加参考 **`rel_l2 ≤ 5e-3`**，无非预期 `NaN/Inf`。**待 M5 真实模型质量验证充分通过后，再决定是否将快速路径切为默认**；同时在 M4 保留 FP32 scratch `[T, H]` `atomicAdd` + BF16 cast 作为非确定性 FP32 归约快速消融对照。
   - **端到端 Fused MoE vs 未量化 BF16 参考**：`cos_sim ≥ 0.995`（拦截 gate/up 颠倒与 scale 错位）。
   - M1/M4 需额外在**至少 1 个真实 `Qwen3-30B-A3B-FP8` 权重切片**（HTTP range 或单 tensor 提取，免费、不下载整模型）上执行上述精度回归。

---

## 5. 公共 API 与框架集成契约

暴露 3 层：纯 C++ 头文件 API（`hypergemm::*`）→ PyTorch `TORCH_LIBRARY(hypergemm, ...)`（注册 `meta` fake kernel 与 `CUDA`，无 Python 派发税、兼容 `torch.compile` 与 `CUDA Graph`）→ Python 封装（`hypergemm.*`）及薄适配层（`vLLM` `FusedMoEExpertsModular`、`FlashInfer` `MoERunner`）。

- **通用 FP32 Scale 零拷贝布局约定（自主选型）**：`a_scale` / `a1_scale` 与 `b_scale` 的布局**相互独立**（支持混合 MN-major `a_scale` + K-major `b_scale`，内核通过 1 个 `bool kAScaleIsMNMajor` 模板参数与 `(stride_m, stride_k)` 零拷贝支持）：
  - `a_scale` / `a1_scale` 支持 3 种零拷贝布局：(1) K-major `[M, K//128]`（stride `(K//128, 1)`）；(2) 转置连续 MN-major `[K//128, M]`（stride `(M, 1)`）；(3) vLLM/DeepGEMM 列主序视图 `[M, K//128]`（stride `(1, M_pad)`，`stride(0)==1` 且 `M_pad ≥ M`）。其他非连续布局直接 `TORCH_CHECK` 报错，不做静默拷贝。当方阵退化（`M == K//128`，如 `M=16, K=2048`）时，通过可选参数 `a_scale_layout: Literal["auto","MK","KM"]="auto"`（`"auto"` 默认 `"MK"`）消除歧义。
  - `b_scale` 支持 2 种零拷贝布局：`[N//128, K//128]`（`"NK"`，vLLM 默认）与 `[K//128, N//128]`（`"KN"`，`SM12xFp8` 兼容）；Grouped/MoE 前置 `E` 维；因 `N == K`（如 `4096×4096`）时形状与 stride 相同，由显式参数 `b_scale_layout: Literal["NK","KN"]="NK"`（`fused_moe_fp8` 为 `w_scale_layout="NK"`）指定，不做猜测。
- **`TORCH_LIBRARY` Schema 拆分**：因 PyTorch `TORCH_LIBRARY` 不支持动态返回类型，`do_finalize=False` 在底层注册为独立 schema `fused_moe_fp8_unfinalized`（返回 `(Tensor, Tensor, Tensor)`），Python `fused_moe_fp8(..., do_finalize=...)` 统一封装。
- **Workspace 与 CUDA Graph 约定（自主选型）**：
  - **纯 C++ API（`libhypergemm`）**：`fp8_grouped_gemm_nt_contiguous` 与 `fused_moe_fp8` 均不持有隐藏分配，必须由调用方传入 `(void* workspace, size_t workspace_bytes)`，并提供 `grouped_gemm_workspace_bytes(...)` 与 `moe_workspace_bytes(...)` 查询函数。
  - **PyTorch / Python API（`TORCH_LIBRARY`）**：两者均提供可选 `workspace=None`（`uint8` 预分配张量）；当 `workspace=None` 时，直接通过 PyTorch **`at::empty`（`CUDACachingAllocator`）** 分配临时缓冲（原生支持 CUDA Graph 私有池与 `CUDAGraphTrees` 并发安全，replay 期间零 `cudaMalloc`，不自建跨图共享的 `WorkspacePool`）。

### 5.1 四个核心算子
1. **`fp8_gemm_nt(a, b, a_scale, b_scale, *, out_dtype=bfloat16, out=None) -> Tensor`**
   - `a: [M, K]` `e4m3fn`（K-major 连续），`b: [N, K]` `e4m3fn`（K-major 连续），`out: [M, N]` `bfloat16` 或 `float32`。
   - `a_scale` / `b_scale` 按上述零拷贝布局约定自动识别（亦可通过 C++ API 显式指定 stride）。
   - 对齐：`M ≥ 1` 任意（`M == 0` 直接返回空张量）；`K % 128 == 0`, `N % 128 == 0`。
2. **`fp8_grouped_gemm_nt_contiguous(a, b, a_scale, b_scale, m_offsets, *, out_dtype=bfloat16, out=None, workspace=None, tile_policy="auto") -> Tensor`**
   - `a: [M_cap, K]` `e4m3fn`（按专家紧致排列，**无需行填充**），`b: [E, N, K]` `e4m3fn`。
   - `m_offsets: [E+1]` `int32` GPU 张量（单调不减前缀和，`m_offsets[0] == 0`，`m_i = m_offsets[i+1] - m_offsets[i] ≥ 0`，允许 `m_offsets[E] ≤ M_cap` 以支持 CUDA Graph 固定容量缓冲区与零 token 专家）。
   - `a_scale` / `b_scale` 按上述零拷贝布局约定自动识别。
3. **`fp8_grouped_gemm_nt_masked(a, b, a_scale, b_scale, masked_m, *, out_dtype=bfloat16, out=None) -> Tensor`**
   - `a: [E, max_M, K]`，`masked_m: [E]` `int32` GPU 张量（`0 ≤ masked_m[e] ≤ max_M`），面向 EP CUDA Graph 低延迟 decode。
4. **`fused_moe_fp8(hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights, *, a1_scale=None, w1_order="gate_up", a_scale_eps=1e-12, apply_router_weight_on_input=False, local_expert_offset=0, do_finalize=True, deterministic=True, reduction_mode="auto", tile_policy="auto", workspace=None, out=None)`**
   - `hidden_states`: `[T, H]` `bfloat16`（内部动态量化）或 `e4m3fn`（须同时传入 `a1_scale`，按上述 3 种零拷贝布局识别，直连 vLLM 已量化输入）。
   - `w1: [E_local, 2I, H]`、`w2: [E_local, H, I]` `e4m3fn`；`w1_order` 默认 `"gate_up"`（对齐 vLLM），支持 `"up_gate"`（对齐 FlashInfer 规范，零拷贝指针偏移切换）。`w1_scale` / `w2_scale` 自动按 `"NK"` / `"KN"` 识别。
   - `topk_ids: [T, top_k]` `int32`（超出 `[local_expert_offset, local_expert_offset + E_local)` 或 `< 0` 的槽位自动忽略，支持连续 EP；非连续 `expert_map` / EPLB 不写入核心内核，由 `vLLM` 适配层在调用前做一次 `expert_map[topk_ids]` 映射）；`topk_weights: [T, top_k]` `float32`。
   - **`do_finalize=True`**：返回 `[T, H]` `bfloat16`（无本地专家的 token 填 `0`）。
   - **`do_finalize=False`（精确 EP 返回契约）**：返回 3 元组 **`(fc2_out, token_map, m_offsets)`**：
     - `fc2_out: [M_cap, H]` `bfloat16`（**未乘 `topk_weights`**，`M_cap = T * top_k`）；
     - `token_map: [M_cap]` `int32`，存储**展平路由槽位号 `s = t * top_k + k`**（外部 EP combiner 通过 `t = s // top_k, k = s % top_k` 索引 `topk_weights[t, k]` 或写回 `[T, top_k, H]`）；
     - `m_offsets: [E_local + 1]` `int32` 前缀和；**尾区 `[m_offsets[E_local], M_cap)` 为未定义**（调用方仅读 `[0, m_offsets[E_local])`）。
     - CUDA Graph 场景下 `out` 可传入预分配的 3 元组 `(fc2_out, token_map, m_offsets)`。
   - **`deterministic` 与 `reduction_mode`（用户修订）**：`deterministic=True` 为 **v1 默认**（严格正确性路径，FC2 写 `fc2_out` 后执行 FP32 累加的确定性 `top_k` 归约）。`deterministic=False` 时 `reduction_mode` 可选 `"fp32_atomic"`（默认非确定性安全路径：FP32 scratch `atomicAdd` + BF16 cast，保持 `rel_l2 ≤ 5e-3`）或 `"bf16_atomic"`（显式 opt-in 快速路径：原生 `BF16x2` `atomicAdd` 直接融合 scatter-add，独立容限见 §4.3；待 M5 模型质量验证后再决定是否设为默认）。
   - **`tile_policy`（与门控 G3 联动）**：默认构建仅编译与暴露 **`{"auto", "static_128", "static_64", "static_32", "static_16"}` + M3 门控 G3 胜出的动态策略**（保持发布版 AOT 仅 `~8–14` 个 kernel）；完整 8 策略（含被淘汰的 `"ramp_rt"`/`"two_bucket"`/`"hetero_l2"`）仅在 CMake 开启 `-DHYPERGEMM_ENABLE_ALL_SCHEDULERS=ON` 时于 `grouped_gemm_nt_contiguous` 上保留用于消融复现；调用未启用的策略触发明确 `TORCH_CHECK`。
   - 对齐：`H % 128 == 0`, `I % 128 == 0`（4 个目标模型全部满足）。

### 5.2 框架适配层范围（M5，自主选型）
- **交付形态**：**仓外（out-of-tree）薄 Python 适配层**（不 fork vLLM）：`adapters/vllm.py`（实现 `vLLM@8d681637ea60` `FusedMoEExpertsModular` 子类 + 附带 ~15 行可选 `patches/vllm_register.diff` 注册进 `oracle/fp8.py`）与 `adapters/flashinfer.py`（实现 `FlashInfer 0.7.8` `MoERunner` 子类）。
- **覆盖路径（v1 最小闭环）**：覆盖标准 `[T, H]` MoE 路径（TP 与 AllGather EP）及 Dense `fp8_gemm_nt` 辅助封装；**不**在 v1 `vLLM` 适配层中接入 DeepEP 预派发 masked 路径（底层 `fp8_grouped_gemm_nt_masked` 算子独立提供并单测）。
- **本地 vs 云端验证**：本地 M5 冒烟测试中，`FlashInfer` 适配层对**真实已装 `flashinfer 0.7.8`** 运行；`vLLM` 适配层本地先用轻量契约 mock 完成前期开发验证（**mock 仅限前期**），**真实 `vLLM` 推理集成与端到端性能/质量对比是最终项目的核心必需交付目标**（若本地 `vLLM` wheel 可免重编安装则优先本地跑通单层集成，完整 `Qwen3-30B-A3B-FP8` 端到端待 M5 经用户确认租用云端 GPU 后执行）。

---

## 6. 核心内核微架构设计

### 6.1 共享 SM120 `QMMA.SF(0x7F)` 主循环
- **CTA 与 Warp 分工**：**384 线程（12 warps）** = 1 个 Producer Warpgroup（`128` 线程，`warpgroup_reg_dealloc<40>()`，仅 warp 8 lane 0 发射 TMA，warp 9 可选负责 FP32 scale `cp.async`）+ 2 个 Math Warpgroups（`256` 线程，`warpgroup_reg_alloc<232>()`；总计 `128×40 + 256×232 = 64,512 ≤ 65,536`）。Warp 划分：`BM ≥ 64` 为 `(4, 2)`，`BM < 64` 为 `(2, 4)`。
- **零 TMA Tensormap 更新（Grouped GEMM）**：
  - `B [E, N, K]` 使用**单个全局 3D TMA 描述符** `(K, N, E)`；`N % 128 == 0` 保证无跨专家越界。
  - `A [M_cap, K]` 使用**单个全局 2D TMA 描述符** `(K, M_cap)`；因 `K % 128 == 0`，任意 `m_offsets[e]` 起始行均为 128-byte 对齐。专家尾块若跨入下一专家起始行，其结果在 epilogue 中按 `row < row_end` 谓词丢弃（GEMM 不同 M 行完全独立，不会污染有效行；超出 `M_cap` 由 TMA 硬件自动零填充）。
- **FP32 Promotion 流水线**：维护 `tmp_acc`（`K=128` 块内 4 步 `QMMA.SF`）与 `final_acc`（已缩放累加）。在 `ks == 3` 处，**先**释放当前 SMEM stage（`mbarrier.arrive`）、等待下一 stage 并预取 `ldmatrix(ks=0)`，**再**执行 `final_acc = fmaf(tmp_acc, sa * sb, final_acc); tmp_acc = 0`（隐藏 `ldmatrix` 与 `mbarrier` 延迟，避免 `SM12xFp8` FC1 的停顿）。
- **M1 待消融主循环配置（均在 `101,376 B` = 99 KiB SMEM 内）**：
  - `V1`：`128×128×128`，`B128` swizzle，`s=3` + `union_smem`（`~98.5 KiB`，epilogue 复用 SMEM）或 `s=2` + 独立 `SMEM_D`（`store_m=64`, `82 KiB`）。
  - `V2`：`128×128×64`，`B64` swizzle，`s=4`（`64 KiB`）+ 独立 `16 KiB` `SMEM_D`（`store_m=64`），每 2 个 stage 执行一次 `K=128` promotion（支持 TMA-store epilogue 与下一 tile TMA-load 完全重叠）。
  - `V3`：`128×64×128` / `64×128×128`，`s=3`（`~74.5 KiB`，双累加器仅 `64r`，留出 `168r` 寄存器余量）。
  - 小 M / Decode 配置：`32×128×128`、`16×128×128`（`s=4`）及 `swap-AB`（`M ≤ 16`）。

### 6.2 融合 MoE 3-Kernel 流水线（消除 `SM12xFp8` FC1 瓶颈）
1. **`q0_route_and_plan`**：
   - 量化 `hidden_states`（`1×128` → FP8 + MN-major FP32 `a1_sf`），当 `do_finalize=True` 且 `deterministic=False` 时顺带将 `output [T, H]` 清零（省去独立 `cudaMemsetAsync`）。
   - 计算 `m_offsets`、`token_map`、`token_weights`（`M_cap ≤ 1024` 单 kernel；更大时 `count + prefix + assign`），并写入设备端 `TaskDesc` 队列与路由统计摘要（全 GPU 完成，零 CPU sync）。
2. **`fc1_swiglu_quant`（规避 `256 > 232` 寄存器溢出）**：
   - *设计关键推导*：若在 `256` 数学线程上直接做 `BM=128, BN_out=128`（同时算 `gate`+`up` 共 `256` 列），双累加器需 `2 × 128 × 256 / 256 = 256` 寄存器/线程，**超出 `232r` 上限**。
   - **主方案（`FC1-A`）**：**`BM=64, BN_out=128, BK=64, s=4`**（`sA=4K, sBg=8K, sBu=8K = 20 KiB/stage`，`4×20 = 80 KiB` + `16 KiB` 缓冲 = `96 KiB`；双累加器 `128r`，`104r` 余量），配合 **M-first L2-swizzled 调度**（`group_m` 按 `l2_bytes` 自动选为 `4..8`，保证同一 `N`-tile 的 `Bg+Bu` 在 L2 中跨多个 `M`-tile 复用，彻底消除 `SM12xFp8` 在 Mixtral 上的 4 次 DRAM 抖动！按 `1800 GB/s` L2 计算，`BM=64` 的 `AI = 128 FLOP/B → 230 TF > 205 TF`，L2 内完全计算受限）。
   - **备选消融（`FC1-B`）**：`BM=128, BN_out=64` 同 CTA 连续算相邻两个 64 列半块再合并 `1×128` `amax`（仅在 `FC1-A` 受 L2 带宽限制时启用）。
   - **单 pass 寄存器归约量化 Epilogue**：因为 `BN_out=128` 整块位于同一 CTA（跨 `2` 个 N-warp），`h = silu(g) * u` 在 FP32 寄存器内完成 warp 内 `amax` 归约，仅通过 `64×2×4 = 512 B` SMEM + **1 次 barrier** 合并两半 warp `amax`，直接以 `h * (448.0f / max(amax, eps*448.0f))` 量化（**消除 `sC` 双读、消除逐元素除法、省去 2 次 barrier**），仅每行 1 个 lane 写回 `sf1`（消除 8× 冗余写）。
   - **TMA Gather4 消融**：默认使用 SM120 `cp.async.bulk.tensor.2d.gather4` 直接按 `t = token_map[p] / top_k` 读 `a1_q[T, H]`（免去 `T=8192` 时 `128 MB` token scatter）；M4 与显式 permute 做一次消融对照。
3. **`fc2_finalize`**：读取已按专家紧致排列的 `q1 [M_cap, I]`（无需 gather）与 `w2 [E_local, H, I]`；`do_finalize=True` 时乘 `token_weights` 并以原生 `BF16x2` `atomicAdd` 写回 `output`（`deterministic=True` 时走确定性两段归约）。

### 6.3 路由感知调度（M3 消融矩阵，全部 100% GPU 端 / CUDA Graph 安全）
跨 `sm_count` 与 `l2_bytes` 的 L2 swizzle 宽度按 `(sm_count / group_m) * b_tile_bytes ≤ 0.75 * l2_bytes` 解析计算（如 5060 Ti `36 SM / 32 MiB` 上 `Mixtral FC1` `1 MiB` tile 得 `group_m ≈ 2..4`；`Qwen3-30B` `256 KiB` 得 `group_m = 1..2`；`DeepSeek-V3` `H=7168` `896 KiB` 得 `group_m = 2..4`）。

4 种候选策略同台消融（均按 `m_i` 从大到小 heaviest-first 排程以压低尾波）：
- **`S0`（Static）**：按 `T` 静态固定 `BM`（基线）。
- **`S1`（RaMP-style）**：GPU 端 `plan` 根据 `{actE, max_m, pad128, pad64, pad32}` 与解析代价模型，为整次调用选定 **1 个** `BM ∈ {16, 32, 64, 128}`（单内核多态入口）。
- **`S2`（Two-bucket）**：`plan` 将专家拆分为 `bulk`（`m_i ≥ thresh`，`BM=128`）与 `small`（`0 < m_i < thresh`，`BM=32/64`）两个任务队列，顺序（或双 stream + event）启动两个各自独立编译的最优寄存器内核（空队列 CTA 首条指令即退出，零 CPU sync）。
- **`S3`（Single-kernel L2-co-scheduled 异构 Tile）**：`plan` 生成按 `(expert, n_tile)` 聚合的 `TaskDesc{expert_id, row_start, row_count, n_block, mode}` 队列。bulk 块（`row_count ≥ 128`）用 `(4, 2)` warp 跑 `BM=128`；紧随同一 `(expert, n_tile)` 后的尾块（如 `1..64`）复用刚热在 L2 里的 `B` 权重，**8 个数学 warp 重排为 `(2, 4)`** 跑 `BM=64`（或 `(1, 8)` / `BM=32`），在保持 8 warp 全满的前提下削减 `50%` `QMMA.SF` 指令。*(诚实权衡：`S3` 与 `BM=128` 共享 `232r` / 1 CTA/SM 占用率，且 `plan` 需控制在 `< 10 µs`；若实际收益 `< 3%` 优于 `S1/S2`，按门控 G3 直接淘汰。)*
- *关于 Elastic-M（`128+32` B-stationary 尾块吸收）*：前置建模（[vram_tile_model.txt](../../experiments/prespec/vram_tile_model.txt)）显示因 `Qwen3`/`DSV3` 在 `zipf_1.0` 下超过半数专家 `m_i < 128`，仅减少 `2.4%–6.9%` 的 `B` 访存且寄存器余量从 `104r` 压至 `~72r`，故**不纳入 v1 必做**，仅作 `DeepSeek-V3 H=7168` 出现 L2 抖动时的备选。

---

## 7. 仓库结构与里程碑（假设优先）

### 7.1 仓库布局（`HyperGEMM/`）
```text
HyperGEMM/
├── LICENSE                      # Apache-2.0
├── README.md                    # 定位、复现命令、实测数据表（区分实测与范围）
├── CMakeLists.txt               # nvcc -gencode compute_120f,sm_120f -lineinfo -Xptxas=-v
├── pyproject.toml               # scikit-build-core / torch 扩展打包
├── third_party/cutlass/         # 钉死 39443ce4b67b（仅引用 5 个叶子头文件）
├── csrc/
│   ├── include/hypergemm/       # 公共 C++ API、张量描述符、错误码
│   ├── kernels/
│   │   ├── ptx_sm120.cuh        # QMMA.SF(0x7F)、TMA 2D/3D/gather4、mbarrier、BF16x2 atomic
│   │   ├── mainloop_fp8_sm120.cuh
│   │   ├── scheduler_sm120.cuh  # L2 swizzle + S0/S1/S2/S3 调度器
│   │   ├── dense_fp8_gemm.cu
│   │   ├── grouped_fp8_gemm.cu
│   │   └── fused_moe_fp8.cu     # q0_route_and_plan, fc1_swiglu_quant, fc2_finalize
│   ├── runtime/                 # DeviceProps(sm_count, l2_bytes), workspace_bytes 查询, TMA desc 构造
│   └── bindings/torch_ops.cpp   # TORCH_LIBRARY(hypergemm) + CUDA Graph 安全检查
├── python/hypergemm/
│   ├── __init__.py
│   ├── ops.py                   # Python 封装 + fake/meta 注册
│   └── adapters/{vllm.py, flashinfer.py}
├── patches/vllm_register.diff   # 可选 ~15 行 vLLM oracle 注册补丁
├── tests/                       # FP64 参考、legacy QMMA 0-ULP 对照、CUDA Graph、EP、真实权重切片
├── benchmarks/                  # 四层基线对比、消融脚本、ncu/nsys 封装、真实 trace 加载器
└── docs/
    ├── superpowers/specs/       # 本 Design Spec
    ├── architecture.md          # 面向后续技术复盘的架构与微架构详解
    └── experiments/             # 各里程碑实验日志、原始 CSV、失败记录与消融结论
```

### 7.2 里程碑与 Go/No-Go 门控（先验核心假设，后建外围工程）
- **M0 — 最小骨架与严谨基线环境**：初始化 Git 仓库、构建脚本、FP64 参考、legacy `QMMA` 0-ULP 参考 kernel、冷/热 L2 计时与 NVML 频率/降频日志框架；若用户已装 `libdw-dev`，无 stub 重编 `DeepGEMM` 复核基线。
- **M1 — 核心假设 #1 验证：Dense `fp8_gemm_nt`**：实现 `V1/V2/V3` + 小 M `swap-AB` + L2 swizzle；验证 `sm_120f`、`QMMA.SF` SASS、零 spill、0-ULP 对照与 FP64 精度；在 `4096³/8192³` 与 LLM Linear shapes 上跑 `ncu` 迭代优化。**未达标 `G1` 时自主多轮优化，达标或确认最优物理上限后进入 M2**。
- **M2 — Ragged Contiguous & Masked Grouped GEMM**：实现零 tensormap 更新的 2D/3D TMA Grouped GEMM（任意 `m_i ≥ 0`、零 token 专家、CUDA Graph 固定容量缓冲）；四模型均匀与倾斜静态基线达标（**门控 G2**）。
- **M3 — 核心假设 #2 验证：调度器消融（`S0/S1/S2/S3`）**：在四模型 `uniform`/`zipf`/`topk_only` 与真实 `Sage-A1.5` trace 上完成延迟 + `ncu`（L2 命中率、stall 分布、occupancy）消融；按 **门控 G3** 锁定最终调度器并归档负结果。
- **M4 — 端到端 Fused MoE**：实现 `q0_route_and_plan`、`fc1_swiglu_quant`（消融 `FC1-A` vs `FC1-B`、TMA gather4 vs scatter）、`fc2_finalize`（`BF16x2` atomic + deterministic + EP `do_finalize=False`，可选消融 FP32 scratch atomic）。**若 `S3` 在 M3（`BM=128`）通过 `G3`，在 M4 须针对 `FC1-A`（`BM=64`）与 `FC2`（`BM=128`）分别复测门控**（允许 `FC2` 用 `S3`、`FC1-A` 用 `S1/S2` 以避免无谓复杂度）。对标 `sm12x_dsfp8`、`triton_fp8_bw`、`cudnn_frost_mxfp8`、`DeepGEMM nv_dev`（eager + CUDA Graph），验证真实 `Qwen3-30B-A3B-FP8` 权重切片精度与 `nsys` 零 CPU sync（**门控 G4a–d**）。
- **M5 — 打包、框架适配、文档与可选云端 E2E**：构建 `wheel`、`vLLM`/`FlashInfer` 薄适配层与冒烟测试、补齐 `docs/architecture.md` 与完整实验复盘。**经用户二次确认后**，租用 RTX PRO 6000 Blackwell 96 GB（或 `2× 5090`）跑真实 `Qwen3-30B-A3B-FP8` 端到端验证：验收项为 greedy-decode/logit 一致性 + 短切片 WikiText-2 perplexity 对照（无需数小时全量 `lm-eval`）+ `T=1024/4096/8192` prefill TTFT 与 decode TPOT（对比 `Triton` FP32 与 `DeepGEMM` UE8M0）+ 采集真实路由 trace，并评估是否向上游提 PR。

### 7.3 迭代止损与评测纪律
- **公平评测**：每次对比均记录冷缓存（`128 MiB` L2 flush）与热缓存、eager 与 CUDA Graph、纯 GEMM 与端到端、p50 中位数与 IQR、NVML 实际 SM 频率/功耗/温度/降频原因。
- **`ncu` 必填指标**：`sm__pipe_tensor_cycles_active`、`lts__t_sector_hit_rate`、`dram__bytes_read`、`smsp__warp_issue_stalled_*`、registers/thread、SMEM、achieved occupancy。
- **止损上限**：同一里程碑内若连续 **3 轮**有针对性的优化均未能带来 **`≥ 2%`** 提升，立即停止盲目迭代，记录已尝试方案与 `ncu` 瓶颈；若低于 Go/No-Go 门控则向用户升级汇报。
- **禁止静默放宽**：`--use_fast_math` 全局关闭；所有 AOT kernel 以 `-Xptxas=-v` 记录寄存器与 `lmem` spill（主循环要求 `0 B` spill）。
