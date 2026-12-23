# Phase-1 Spike 报告：RTX 5060 Ti（SM120）硬件能力、cuBLASLt 13.2.1 支持矩阵与性能分布

> [!NOTE]
> **性质说明（Throwaway Spike）**：本报告全部代码、脚本、日志与原始 CSV 均保存在独立的 scratch 目录 `spike_phase1`，正式仓库 `HyperGEMM` 未写入任何文件，也未提前确定最终项目方向或架构。

---

## 核心结论摘要

1. **SM120 硬件实测与 P2/SASS 关键发现**：
   - 显存位宽 128-bit，理论 P0（14001 MHz）带宽 **448.0 GB/s**；CUDA 负载下实际进入 **P2 状态（13801 MHz，理论 441.6 GB/s）**，实测读峰值 **426.1 GB/s**（512 MiB `uint4`），32 MiB L2 悬崖极清晰（≤32 MiB 读峰值 **~1.8–2.0 TB/s**，40 MiB 骤降至 **420 GB/s**）。
   - `sm_120a` Tensor Core 微基准（实测 SM 频率 ~2827–2865 MHz，高于标称 boost 2587 MHz）：
     - `BF16/FP16 (FP32 acc)`：**512 FLOP/clk/SM**（**52.5 TFLOPS**）
     - `FP16 (FP16 acc)`：**1024 FLOP/clk/SM**（**102.5 TFLOPS**）
     - `FP8 (legacy QMMA.16832.F32)`：**1024 FLOP/clk/SM**（**105.1 TFLOPS**）
     - `MXFP8 (QMMA.SF.16832.F32.E8)` 与 `W4A8 (QMMA.SF.16832.F32.E4M3.E2M1.E8)`：**2048 FLOP/clk/SM**（**205.0 / 207.3 TFLOPS**）——比 legacy `QMMA.F32` 快 **2×**，且实测累加尾数阈值同为 **20 bits**。
     - `MXFP4 (OMMA.SF.16864.F32.E8)` 与 `NVFP4 (OMMA.SF.16864.F32.UE4M3.4X)`：**4096 FLOP/clk/SM**（**414.4 / 414.6 TFLOPS**，实测尾数 **23 bits**）。
   - **`cuBLASLt 13.2.1` 的 `FP8 scalar` 已绕开半速路径**：`8192³` 实测 **183.6–184.5 TFLOPS**（达 205 TFLOPS 的 **90%**），证明其内部已使用 2048 FLOP/clk/SM FP8 路径。
2. **`cuBLASLt 13.2.1` 在 SM120 上的核心结构性缺口**（*注：仅代表 cuBLASLt 自身，不代表开源生态缺失；开源基线留待 Phase-2 验证*）：
   - **运行时完全不支持**：`CUBLASLT_BATCH_MODE_GROUPED`（全部精度返回 `NOT_SUPPORTED` / `INVALID_VALUE`，与官方文档 `10.x, 11.0` 一致）、`FP8 rowwise (OUTER_VEC_32F)`、`FP8 block-scaled 1×128 / 128×128`（DeepSeek 风格，官方文档仅 9.0）、`MXFP4 (E2M1 + VEC32_UE8M0)`（官方文档仅 `VEC16_UE4M3` 支持 FP4）。
   - **已支持但算法池极度贫瘠**：`BF16/FP16/FP8 scalar` 有 **72–401** 个合法配置；而 **`MXFP8` 全 102 个 Shape 只有 1 个固定配置**（`algo=70, tile=128×128, stages=128xAUTO, splitK=1`），**`NVFP4` 仅 1–2 个配置**（同样仅 `tile=128×128`，97/102 为 `splitK=1`，仅 5/102 触发 `splitK=-2`）。
   - **窄 N / 小 M 场景严重浪费算力与带宽**：在 Qwen3-30B-A3B 单专家 Shape（`1536×2048`、`768×2048`、`2048×768`）`M=1..128` 上，`128×128` tile 仅生成 **6–16 个 CTA**（36 SM 利用率 17%–44%），`NVFP4` 冷缓存 Roofline 效率跌至 **17%–38%**，`MXFP8` 跌至 **21%–42%**，甚至慢于 `FP8 scalar` 或 `BF16`。
   - **MoE 动态路由与端到端代价**：`NVFP4` 单流循环（`seq_loop`）在 Qwen3-30B-A3B `E=128, top_k=8` 下仅达 **29%–42% Roofline**；8-stream 并发（`multi_stream_8` / `ms8_graph`）可提速 ~2×，但在 `T=1`（`actE=8`）与 `down` 投影上仍仅 **53%–73% Roofline**——且在真实动态路由下，无法跳过 GPU→CPU 路由同步，难以直接套用预捕获的 `ms8_graph`。同时 `128×4` SF padding 在 `T=16, actE=128` 下造成 **128× 激活 SF 膨胀**（`16 KB → 2048 KB`，是 FP4 激活本体的 16×）。
   - **动态量化开销不可忽视**：即使使用已跑满 **401–431 GB/s**（~95–101% DRAM 峰值）的向量化融合量化+Swizzle Kernel，在 `M=4096` 的 `NVFP4` 计算密集区仍占纯 GEMM 的 **25.8%–59.5%**（若加动态 per-tensor `amax` 则达 **44.5%–77%**）；相比之下 `cuBLASLt` 融合输出量化（`outFP4`）仅增加 **+4%–26%**，但无法跨越 `RMSNorm` / `SwiGLU` 边界。
3. **Qwen3-30B-A3B 显存核实结论（纠正此前估算）**：
   - 精确到单参数为 **30,532,122,624**（`61,064,245,248 B` BF16，与 HF index 零误差）。
   - 在本机 RTX 5060 Ti（`15.47 GiB` 总显存，扣除桌面 ~0.46 GiB 与 CUDA 上下文/工作区 ~0.50 GiB 后可用 **~14.51 GiB**）上，**标准 NVFP4 / MXFP4 完整模型均无法单卡常驻**（`NVFP4 exp + BF16 attn/emb/lm` 需 **18.06 GiB**，即使全线性层 NVFP4 + BF16 emb/lm 仍需 **16.85 GiB**，全 MXFP4 仍需 **15.12 GiB**，尚未计入 KV Cache）。
   - 本卡完全适合 **Qwen3-30B-A3B 的单层/多层核函数基准与数值验证**（单层 128 专家 NVFP4 仅 `324 MiB`）；若需**完整单卡端到端推理验证**，推荐 **OLMoE-1B-7B**（NVFP4 ≈ `3.90 GiB`）、**DeepSeek-V2-Lite 15.7B**（NVFP4 ≈ `9.52 GiB`）或稠密 **Qwen3-8B / 14B**（NVFP4 ≈ `5.96 / 9.82 GiB`）。
4. **推荐进入 Phase-2 Spike 的 2 个候选方向**（按优先级）：
   - **候选 1（主推）**：**SM120 原生低精度（NVFP4 / MXFP4 / MXFP8）MoE Grouped GEMM & 窄 N/小 M 高效内核（含无重排/融合量化边界）**——在 Phase-2 对比 `CUTLASS 4.x`、`FlashInfer`、`Marlin`（W4A16/FP4）与 `Triton`。
   - **候选 2（备选/对照）**：**SM120 细粒度 Block-Scaled FP8（`1×128 / 128×128`）利用 `QMMA.SF` 2048 FLOP/clk/SM 路径**——在 Phase-2 对比 `CUTLASS Example 87` 与 `Triton`（DeepSeek-V3/Qwen3 FP8 推理）。

---

## 1. 环境与工具链核实

完整原始记录见 `env.txt` 与 [runtime_versions.txt](runtime_versions.txt)。

| 项目 | 实测值 | 备注 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti（`sm_120`, 36 SMs） | 挂有桌面/远程桌面（~468 MiB），Persistence Mode Off |
| Driver / CUDA Driver API | `595.112.07` / `13020`（CUDA 13.2） | — |
| CUDA Toolkit / Runtime | `13.1.115` / `13010` | **重要**：block-scaled PTX 必须用 `-gencode arch=compute_120a,code=sm_120a`（`-arch=sm_120a` 在 `nvcc` 中未生成 `compute_120a` 会报错） |
| `cuBLAS` / `cuBLASLt` 运行时 | **`130201`（13.2.1）** | `cublasLtGetCudartVersion() = 13000` |
| 编译器 / Profiler | `g++ 15.2.0`、`ncu 2025.4.1`、`nsys 2025.5.2` | `cmake` 未安装；使用 `make` |
| Profiling 权限 | `RmProfilingAdminOnly=1`，`perf_event_paranoid=4` | Phase-2/正式阶段如需 `ncu` 硬件计数器或锁频需 `sudo` |
| SM 资源 | 1536 threads/SM（48 warps），65536 regs/SM，24 blocks/SM | SMEM 100 KiB/SM，**opt-in 上限 99 KiB**（101,376 B + 1 KiB reserved） |
| 显存与 L2 | `16,610,820,096 B`（**15.47 GiB**），128-bit，**L2 32.00 MiB** | L2 persisting 上限 20 MiB；ECC Off |
| 频率与功耗墙 | 标称 boost **2587 MHz**（max 3090 MHz），mem max 14001 MHz | 默认/当前功耗墙 **180 W**（max 206 W）；CUDA 下实测 mem 降频至 **13801 MHz（P2）** |

---

## 2. 硬件上限：理论峰值 vs 微基准实测 vs 实际负载

源码：`01_env_and_microbench.cu`，原始数据：[microbench_bw.csv](microbench_bw.csv)、[microbench_mma.csv](microbench_mma.csv)、`sustained_trace.csv`。

### 2.1 带宽与 L2 Flush 有效性验证

| 基准 | 模式 | 大小 | 中位耗时 (µs) | 带宽 (GB/s) | 备注 |
|---|---|---:|---:|---:|---|
| `read_uint4` | hot | 4 MiB | 8.49 | 7903.7 | L1/L2 命中（36 SM × 128 KiB L1 ≈ 4.5 MiB） |
| `read_uint4` | hot | 12–32 MiB | 100.3 / 18.3 | **1793–2008** | L2 常驻带宽（12–16 MiB 为 16 passes） |
| `read_uint4` | hot | 40 MiB | 99.93 | **419.7** | 刚越过 32 MiB L2 立即跌至 DRAM 带宽 |
| `read_uint4` | hot | 512 MiB | 1259.95 | **426.1** | 95.1% P0（448.0）/ **96.5% P2（441.6）** |
| `read_uint4` | cold | 16 MiB | 45.41 | **369.5** | 相对 hot（1920.6 GB/s）跌至 DRAM，**证实 128 MiB flush 有效驱逐 L2** |
| `copy_uint4` | hot / cold | 16 MiB | 19.15 / 90.11 | 1752.4 / **372.4** | 同上 |
| `copy_uint4` | cold | 256 MiB | 1418.24 | 378.6 | `cudaMemcpyAsync D2D` = 388.1 GB/s |
| `write_uint4` | cold | 256 MiB | 634.88 | 422.8 | — |

### 2.2 Tensor Core 微基准、SASS 指令与累加精度（36 SMs，1024 threads/SM）

| 精度 / PTX 变体 | 实际 SASS（`cuobjdump`） | 理论峰值 @2587 MHz | 理论峰值 @2865 MHz | 微基准实测 (TFLOPS) | 实测 FLOP/clk/SM | `cuBLASLt` 最大实测 (`8192³`/`down`) | 实测尾数阈值 (`02b`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `FP32 FFMA` | `FFMA` | 23.84 | 26.40 | 21.27 | 207 (理论 256) | — | — |
| `FP16 (F32 acc)` | `HMMA.16816.F32` | 47.68 | 52.81 | **52.52** | 512 | 50.9 (97%) | — |
| `BF16 (F32 acc)` | `HMMA.16816.F32.BF16` | 47.68 | 52.81 | **52.53** | 509 | 51.8 (`4096³`, 98%) | — |
| `FP16 (F16 acc)` | `HMMA.16816.F16` | 95.37 | 105.62 | **102.48** | 994 | 90.8 (`4096³`, 87%) | — |
| `FP8 (legacy F32 acc)` | `QMMA.16832.F32.E4M3.E4M3` | 95.37 | 105.62 | **105.07** | 1019 | *(见下方注)* | 20 bits |
| `FP8 (F16 acc)` | `QMMA.16832.F16.E4M3.E4M3` | 190.73 | 211.23 | **204.95** | 1987 | **184.5** (90%) | — |
| `MXFP8 (UE8M0)` | `QMMA.SF.16832.F32.E4M3.E4M3.E8` | 190.73 | 211.23 | **205.04** | 1988 | **170.0** (83%, 混合 `184.0`) | 20 bits |
| `INT8 (S32 acc)` | `IMMA.16832.S8.S8` | 190.73 | 211.23 | **208.15** | 2018 | — | — |
| `W4A8 unsc (E4M3×E2M1)` | `QMMA.16832.F32.E4M3.E2M1` | 95.37 | 105.62 | **105.00** | 1021 | — | — |
| `W4A8 MX (E4M3×E2M1)` | `QMMA.SF.16832.F32.E4M3.E2M1.E8` | 190.73 | 211.23 | **207.25** | 2009 | — | — |
| `MXFP4 (UE8M0)` | `OMMA.SF.16864.F32.E2M1.E2M1.E8` | 381.47 | 422.46 | **414.40** | 4018 | cuBLASLt 不支持 | 23 bits |
| `NVFP4 (UE4M3)` | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` | 381.47 | 422.46 | **414.59** | 4074 | **348.0** (84%) | 23 bits |

> [!IMPORTANT]
> **两个关键硬件细节**：
> 1. **`QMMA.SF` vs `QMMA` 2× 速率差**：在 GeForce SM120 上，legacy `QMMA.16832.F32` 与 unscaled `f8f6f4` 为半速（1024 FLOP/clk/SM），而 `QMMA.SF.16832.F32.E8`（`MXFP8` 与 `W4A8`）为**全速（2048 FLOP/clk/SM）**；在 `02b_extra_checks.cu` 的 `2^p + 8` 精确度探测中，二者阈值完全一致（均 20 bits，即非 Hopper WGMMA 的 13-bit FP22；而 `OMMA.SF` 在 `2^p + 16` 上达 23 bits）。若未来自研 SM120 细粒度 FP8（`1×128/128×128`）或 W4A8 kernel，必须走 `QMMA.SF`（配合 `UE8M0 = 1.0` 或真实块缩放），否则硬件峰值直接腰斩。
> 2. **功耗与持续频率差异**：微基准中常数操作数功耗仅 `51–74 W`（6 秒持续跟踪零降频，BF16 稳定 `52.52–52.60 TFLOPS @2865 MHz`，NVFP4 稳定 `414.94–415.12 TFLOPS @2850 MHz`）；但在 `03_bench_dense` 的真实随机数据大矩阵上，功耗升至 **`100–180 W`**（`fp16_f16acc 8192³` 达 `179.5 W / 73°C / 2745 MHz`），且 714 组中共有 **19 组（2.7%）** 观测到 `sw_pwr` 节流标志（主要出现在 `8192³` 与 `gateup M=2048/4096` 附近；注意 NVML 功耗采样存在数十毫秒滞后）。

后续 Roofline 统一采用实测基准：**DRAM 读峰值 = `426.1 GB/s`**；各模式计算拐点（Ridge Point）：`BF16/FP16(F32)` = **123 FLOP/B**、`FP16(F16)` = **241 FLOP/B**、`FP8/MXFP8` = **481 FLOP/B**、`NVFP4` = **973 FLOP/B**。

---

## 3. 五层次支持矩阵（官方文档 / 头文件 / 运行时 / 数值正确 / 性能）

源码：`02_support_and_correctness.cu`、`02b_extra_checks.cu`、`02c_inspect_algos.cu`。文档对照：`cublas_13_1_docs.html`（CUDA 13.1.0 官方文档 `Scaling Mode Support Overview` 及 `Table 3/4`）。

### 3.1 Dense GEMM（LLM 行主序约定：`Y[M,N] = X[M,K] @ W[N,K]^T` → 列主序 `TN, m_lt=N, n_lt=M, k_lt=K`）

| 模式 | 官方文档 (CC 12.0) | 头文件枚举 | 运行时 (13.2.1) | 合法算法数 (min/med/max) | 非均匀随机 Scale 数值校验 | 性能评价（相对本卡 Roofline） |
|---|---|---|---|---:|---|---|
| `FP16 / BF16 (F32 acc)` | 支持（8.0+） | 有 | `SUCCESS` (全布局) | 82 / 310 / 401 | **PASS**（FP32 输出 `max_rel=0`） | **极强**：大矩阵 95–98%，小 M 大 N 86–96%，窄 N 小 M 45–71% |
| `FP16 (F16 acc)` | 支持 | 有 | `SUCCESS` | 81 / 376 / 379 | **PASS**（`max_rel=0`） | **较强**：大矩阵 83–87%，大 N decode 89–95% |
| `FP8 scalar (E4M3)` | 支持（8.9+，TN） | 有 | `SUCCESS` (TN, NN) | 72 / 279 / 346 | **PASS**（FP32 输出 `max_rel=0`） | **大矩阵强、默认启发式差**：调优后 85–90% 峰值；但 `heur[0]` 最多慢 **2.23×** |
| `FP8 rowwise (OUTER_VEC)` | 仅 9.0 | 有 | `NOT_SUPPORTED` | 0 | — | cuBLASLt 不支持 |
| `FP8 blk128 (V128/B128)` | 仅 9.0 | 有 | `NOT_SUPPORTED` | 0 | — | cuBLASLt 不支持 |
| `MXFP8 (VEC32_UE8M0)` | 支持（10.0+，TN） | 有 | `SUCCESS` (仅 TN) | **1 / 1 / 1** | **PASS**（FP32 `max_rel=0`，BF16 `cos=0.9999985`） | 大 N 强（77–90%），**窄 N / 小 M 弱（21–48%）** |
| `MXFP8 -> FP8` (融合输出量化) | 支持（10.0+） | 有 | `SUCCESS`（不设 `D_SCALE_MODE`） | 1 | 未做独立 FP64 校验 | 仅比 `->BF16` 多 ~2–16 µs |
| `NVFP4 (VEC16_UE4M3)` | 支持（10.0+，TN） | 有 | `SUCCESS` (仅 TN) | **1 / 2 / 2** | **PASS**（FP32 `max_rel=0`，BF16 `cos=0.9999985`） | 大 N 强（75–89%），**窄 N / 小 M 极弱（17–47%）** |
| `NVFP4 -> FP4` (融合输出量化) | 支持（10.0+） | 有 | `SUCCESS` | 1–2 | 未做独立 FP64 校验 | 仅比 `->BF16` 多 ~0–17 µs（`edown 4096` 多 14.7 µs） |
| `MXFP4 (E2M1 + VEC32_UE8M0)` | 不支持（文档要求 FP4 用 `VEC16_UE4M3`） | 各自有 | `INVALID_VALUE` | 0 | — | cuBLASLt 不支持（但硬件 `OMMA.SF` 达 414.4 TFLOPS） |

*对齐与 Epilogue 补充*（见 `support_alignment.csv` 与 `02b_extra.log`）：
- `M`（token 维，`n_lt`）：`MXFP8`、`NVFP4`、`FP8 scalar` 原生支持 `1, 2, 4, 8, 12, 16, 17, 32, 48, 64, 96, 128` 全部通过数值校验（无需 pad `M`，但 `128×4` SF 缓冲区必须按 `round_up(M, 128)` 分配并清零尾行）。
- `K` 对齐（`k_lt`）：`NVFP4` 要求 `K % 32 == 0`（16/48 报错，32/64/96/128 通过）；`MXFP8` 要求 `K % 16 == 0`（16/32/48/64/96/128 均通过）。
- `N` 对齐（`m_lt`）：`NVFP4` 与 `MXFP8` 支持 `1, 8, 16, 32, 64`，拒绝 `17`（与 `BF16` 输出 `ld` 16B 对齐要求一致，即常规需 8 的倍数；`N=1` 为特例）。
- Epilogue：`BIAS`、`RELU`、`GELU` 在 `BF16`、`FP8 scalar`、`MXFP8`、`NVFP4` 上均返回 `OK`（未测 `SILU` 单独枚举及双矩阵 `SwiGLU`）。
- **关于 `NVFP4` `nh=4..6` 但去重后仅 1–2 个的核查**（`02c_algos.log`）：打印全部公开属性（`id, tile, stages, splitk, red, swizzle, custom, cluster, ws, waves`）后确认，4 个 `sk=1` 条目均为 **`id=70, tile=20 (128×128), stages=37 (256xAUTO), sk=1, red=0, swz=0, cust=0, cluster=0, ws=0`**，2 个 `sk=-2` 条目均为 `id=70, tile=20, stages=37, sk=-2, red=2`（`MXFP8` 为 `nh=1, id=70, tile=20, stages=36 (128xAUTO), sk=1`）。二者均缺乏 `64×32` / `64×64` 等小 tile 与通用正整数 `splitK`。

### 3.2 Grouped GEMM（MoE）

| API | 模式 | 官方文档 (CC 12.0) | 运行时 (13.2.1) | 零 Token / 非对齐 |
|---|---|---|---|---|
| `cublasLt` (`BATCH_MODE_GROUPED`) | `FP16` / `BF16` / `FP8 scalar` / `FP8 per-batch` | 仅 **10.x, 11.0** | `NOT_SUPPORTED`（TN/NN、host/dev ptr、u32/i64 avg、`algo=NULL` 全测） | — |
| `cublasLt` (`BATCH_MODE_GROUPED`) | `FP8 blk128` / `MXFP8` / `NVFP4` / `MXFP4` | 不支持 | `INVALID_VALUE` | — |
| `cublasGemmGroupedBatchedEx` | `FP16 (F32)` / `BF16 (F32)` | 支持 | **`SUCCESS`** | 支持 `m_i=0` 与 `m_i=17`（见第 6 节性能） |
| `cublasGemmGroupedBatchedEx` | `FP16 (F16)` / `FP8->BF16` | 不支持 | `NOT_SUPPORTED` | — |

---

## 4. Dense GEMM 性能分布与调优/Workspace 影响

源码：`03_bench_dense.cu`，原始数据：[bench_dense.csv](bench_dense.csv)（714 行）、`bench_dense_ws.csv`（72 行），汇总：`analyze_full.txt`。

### 4.1 规则方阵（Cold TFLOPS (Hot TFLOPS) [占微基准峰值%]）

| Shape | `bf16_f32` (52.5) | `fp16_f16` (102.5) | `fp8_sc_fa0` (205.0) | `fp8_sc_fa1` (205.0) | `mxfp8` (205.0) | `nvfp4` (414.6) |
|---|---:|---:|---:|---:|---:|---:|
| `256³` | 5.5 (12.1) [10%] | 5.5 (12.4) [5%] | 5.5 (11.3) [3%] | 5.5 (11.4) [3%] | 4.1 (7.3) [2%] | 5.5 (9.1) [1%] |
| `512³` | 21.8 (32.5) [42%] | 26.2 (47.1) [26%] | 32.8 (68.1) [16%] | 32.8 (68.3) [16%] | 26.2 (43.2) [13%] | 32.8 (57.6) [8%] |
| `1024³` | 40.3 (43.5) [77%] | 61.7 (75.0) [60%] | 104.9 (132.5) [51%] | 104.9 (132.5) [51%] | 95.3 (125.1) [46%] | 149.8 (202.4) [36%] |
| `2048³` | 49.1 (50.4) [93%] | 75.6 (80.3) [74%] | 144.6 (158.2) [71%] | 145.9 (156.6) [71%] | 140.2 (154.2) [68%] | 262.1 (282.8) [63%] |
| `4096³` | 51.4 (51.8) [98%] | 89.2 (90.8) [87%] | 176.4 (175.6) [86%] | 176.6 (176.0) [86%] | 168.1 (168.1) [82%] | 327.6 (339.6) [79%] |
| `8192³` | 50.0 (50.3) [95%] | 87.4 (87.2) [85%] | 176.6 (183.6) [86%] | 177.6 (184.5) [87%] | 165.0 (164.5) [80%] | 333.5 (337.8) [80%] |

### 4.2 真实 LLM Linear & 单专家 Shape（Cold 延迟 µs / 占冷缓存 Roofline %）

| Workload (`N×K`) | `M` | `bf16_f32` | `fp8_sc_fa0` | `mxfp8` | `nvfp4` | 现象 |
|---|---:|---:|---:|---:|---:|---|
| `qwen3_8b_o` (`4096×4096`) | 16 | 86.0 (92%) | 45.4 (88%) | 49.2 (84%) | 30.7 (74%) | 大 N 较均衡 |
| `qwen3_8b_o` (`4096×4096`) | 512 | 358.0 (91%) | 112.6 (74%) | 123.2 (68%) | 67.9 (**61%**) | 拐点过渡区效率下滑 |
| `qwen3_8b_gateup` (`24576×4096`) | 16 | 512.0 (93%) | 253.6 (94%) | 276.1 (89%) | 154.0 (88%) | 大 N 192 CTA，cuBLASLt 很强 |
| `qwen3_8b_gateup` (`24576×4096`) | 4096 | 16308 (96%) | 4788 (84%) | 5244 (77%) | 2571 (77%) | — |
| `qwen3_8b_down` (`4096×12288`) | 256 | 552.5 (89%) | 164.4 (79%) | 221.5 (**61%**) | 124.5 (**61%**) | Ridge 附近明显低谷 |
| `qwen3_30b_qkv` (`5120×2048`) | 16 | 55.3 (90%) | 30.4 (83%) | 43.4 (**60%**) | 26.7 (**54%**) | `5120/128=40` CTA，36 SM 尾波效应（`36+4`） |
| `qwen3_30b_egup` (`1536×2048`) | 16 | 22.5 (67%) | 14.0 (54%) | 22.5 (**35%**) | 14.3 (**30%**) | 仅 12 CTA / 36 SM（33% 利用率），`M=1..256` 几乎完全平坦 |
| `qwen3_30b_egup` (`1536×2048`) | 128 | 28.3 (60%) | 16.4 (54%) | 22.6 (**41%**) | 14.4 (**38%**) | — |
| `qwen3_30b_egate` (`768×2048`) | 16 | 14.3 (53%) | 12.3 (31%) | 18.4 (**21%**) | 12.3 (**18%**) | 仅 6 CTA / 36 SM（17%）；**`MXFP8` 慢于 `BF16`，`NVFP4` 持平 `FP8`** |
| `qwen3_30b_edown` (`2048×768`) | 16 | 16.4 (46%) | 8.2 (47%) | 12.6 (**32%**) | 10.2 (**22%**) | **`NVFP4` 与 `MXFP8` 均慢于 `FP8 scalar`** |

*注：上表 `%Roofline` 均直接取自 `analyze_full.txt`（`fp8_sc_fa0` 已按 205.04 TFLOPS 峰值计算）。*

### 4.3 启发式 vs 调优、Workspace 敏感性与本轮方法学偏差披露
- **必须调优 `cuBLASLt`**：`fp8_sc_fa0` 的 `heur[0]`（`id=35, sk=4`）在 `qwen3_8b_gateup M=128` 冷缓存下为 `679.6 µs`，而调优后（`id=67, tile=64×64, sk=1`）仅 **`305.2 µs`（快 2.23×）**；`M=64` 快 `2.22×`、`M=256` 快 `2.00×`、`down M=256` 快 `1.92×`。若直接用 `heur[0]` 做基线会严重失真。
- **Workspace 影响**：`0` vs `32` vs `128 MiB` 对比中，`32 MiB` 与 `128 MiB` 几乎无差异；`32 MiB` 相对 `0 MiB` 对 `bf16 qwen3_30b_egup M=16`（`34.8 -> 22.5 µs, sk=2`）与 `nvfp4 qwen3_8b_down M=1024`（`349.7 -> 323.6 µs, sk=-2`）有明显收益；`mxfp8` 始终为 `sk=1, ws=0`，完全不受 workspace 影响。
- **方法学偏差披露**：`03` 的候选初筛是在**热缓存**下完成的，导致 `fp8_sc_fa0 qwen3_8b_down M=1` 选中 `sk=4`（热缓存 `120.2 µs` 最优，但冷缓存 `161.8 µs` **反而不如** `0 MiB` 约束下的 `sk=1` `131.0 µs`）。Phase-2 及正式 Autotuner 必须**分别在冷/热缓存下独立筛选算法**。

---

## 5. 低精度动态量化与 Scale Factor 重排开销

源码：`04_bench_quant_overhead.cu`，原始数据：`bench_quant_overhead.csv`。

先验证量化 Kernel 自身质量（确保不是故意写慢）：
- **数值正确**（`M=17, N=64, K=128` 融合量化+Swizzle 后直接喂 `cuBLASLt`）：`NVFP4 cosine_sim = 0.999958`，`MXFP8 cosine_sim = 0.999995`。
- **实测带宽**（`M=4096`）：融合 `BF16 -> NVFP4 + 128×4 Swizzle` 达 **401–413 GB/s**，融合 `BF16 -> MXFP8 + 128×4 Swizzle` 达 **394–431 GB/s**（已接近 426.1 GB/s DRAM 峰值）。

| Shape (`N×K`) | `M` | `BF16` (µs) | `MXFP8` 纯 GEMM / `+q_fused` / `e2e` (vs BF16) | `NVFP4` 纯 GEMM / `+q_fused` / `e2e` (vs BF16) | `NVFP4` 拆开 `lin+sw` | `NVFP4` `+dyn amax` | `NVFP4` 融合输出 `outFP4` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3_8b_o` (`4096²`) | 16 | 98.3 | 49.2 / 3.7 / 49.2 (2.00×) | 30.7 / 3.7 / 30.7 (3.20×) | 7.5 | 32.8 (3.00×) | 30.7 |
| `qwen3_8b_o` (`4096²`) | 512 | 358.0 | 122.9 / 16.0 / 135.2 (2.65×) | 67.5 / 16.7 / 79.9 (4.48×) | 23.2 | 81.6 (4.39×) | 69.6 |
| `qwen3_8b_o` (`4096²`) | 4096 | 2689.1 | 805.2 / 122.5 / 946.2 (2.84×) | 403.1 / **104.1** / 516.1 (5.21×) | 122.2 | 582.7 (4.62×) | **419.9** (+4.2%) |
| `qwen3_8b_down` (`4096×12288`) | 1024 | 2030.6 | 678.5 / 90.5 / 774.1 (2.62×) | 315.4 / **78.2** / 383.0 (5.30×) | 94.9 | 436.2 (4.66×) | 329.8 (+4.6%) |
| `qwen3_30b_egup` (`1536×2048`) | 16 | 22.5 | 22.5 / 4.4 / **22.5 (1.00×)** | 14.3 / 3.7 / **16.4 (1.38×)** | 7.5 | 18.4 (1.22×) | 14.4 |
| `qwen3_30b_egup` (`1536×2048`) | 512 | 73.4 | 36.5 / 10.6 / 43.0 (1.71×) | 20.8 / **10.6** / 28.7 (2.56×) | 15.0 | 32.4 (2.26×) | 22.6 |
| `qwen3_30b_egup` (`1536×2048`) | 4096 | 521.2 | 166.2 / 59.0 / 217.1 (2.40×) | 90.1 / **53.6** / 137.2 (3.80×) | 62.3 | 159.4 (3.27×) | 98.1 |
| `qwen3_30b_edown` (`2048×768`) | 16 | 12.3 | 12.6 / 3.7 / **14.3 (0.86×)** | 9.9 / 4.4 / **10.2 (1.20×)** | 8.9 | **12.7 (0.97×)** | 10.2 |
| `qwen3_30b_edown` (`2048×768`) | 4096 | 270.3 | 98.0 / 24.2 / 115.7 (2.34×) | 57.0 / **22.9** / 75.8 (3.57×) | 29.4 | 83.6 (3.23×) | 71.7 |

*异常点披露*：`04` 中 `qwen3_8b_down M=4096` 单测 `NVFP4` 纯 GEMM 出现了一次瞬态抖动（`1721.3 µs`，而同期 `e2e=1492.0 µs`、`outFP4=1153.0 µs`、`03` 复测 `1209.7 µs`），因此未列入上表；已保留在原始 CSV 中。

**关键结论**：
- 即使在 413 GB/s 的理想带宽下，`NVFP4` 动态量化在 Prefill（`M=512..4096`）仍带来 **+25%～+59%** 额外耗时（若未融合 Swizzle 再多 `+4–18 µs`；若未做静态全局 scale 需补动态 `amax` 再多 `+10–67 µs`）。
- 在 `qwen3_30b_edown`（`M=1..128`）上，`MXFP8` 端到端慢于或持平 `BF16`（`0.86–1.00×`），带动态 `amax` 的 `NVFP4` 仅 `0.97–1.37×`。
- `cuBLASLt` 的 `outFP4` 说明只要把量化融进前驱 Kernel 尾声（实际 LLM 中即 `RMSNorm + Quant + Swizzle` 或 `SwiGLU + Quant + Swizzle`），即可直接省掉大部分 DRAM 往返。

---

## 6. MoE Grouped GEMM（不同路由分布）

源码：`05_bench_moe_grouped.cu`，原始数据：[bench_moe_grouped.csv](bench_moe_grouped.csv)，精确 `m_i` 分布：[moe_distributions.csv](moe_distributions.csv)。

由于 `CUBLASLT_BATCH_MODE_GROUPED` 在 SM120 不可用，对比了 5 条可用路径（均跳过 `m_i == 0` 专家）：`seq_loop`（单流）、`seq_graph`（单流 CUDA Graph）、`multi_stream_8`（8 流并发）、`ms8_graph`（8 流 CUDA Graph）、`cublas_grouped_ex`（仅 BF16）。

### 6.1 Qwen3-30B-A3B `gate_up`（`E=128, top_k=8, N=1536, K=2048`）与 `down`（`N=2048, K=768`）

| 投影 / 精度 | 总 Token `T` | 总分配 `T×k` | 分布 | 活跃专家 `act/E` | `maxM` / 不均衡度 | `seq_loop` | `ms8_graph` | `multi_stream_8` | `cublas_grp_ex` | 合并下界 `pool_lb` | 最优 %Roof |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gate_up` `BF16` | 1 | 8 | `uniform` | 8/128 | 1 / 1.00 | 144.0 | **127.0** | 135.0 | 131.0 | 118.3 | 93.1% |
| `gate_up` `BF16` | 1024 | 8192 | `uniform` | 128/128 | 64 / 1.00 | 2754.0 | 2634.0 | 2553.0 | **2099.7** | 2027.8 | 96.6% |
| `gate_up` `NVFP4` | 1 | 8 | `uniform` | 8/128 | 1 / 1.00 | 90.1 | **51.8** | 59.4 | N/A | 33.6 | **64.8%** |
| `gate_up` `NVFP4` | 4 | 32 | `half_zero_zipf` | 22/128 | 4 / 2.75 | 236.5 | **125.1** | 128.8 | N/A | 92.5 | **73.9%** |
| `gate_up` `NVFP4` | 16 | 128 | `uniform` | 128/128 | 1 / 1.00 | 1295.4 | 649.5 | **613.2** | N/A | 537.7 | 87.7% |
| `gate_up` `NVFP4` | 16 | 128 | `half_zero_zipf` | 46/128 | 14 / 5.03 | 480.3 | 258.6 | **244.6** | N/A | 194.0 | **79.3%** |
| `gate_up` `NVFP4` | 256 | 2048 | `skewed_zipf` | 124/128 | 249 / 15.08 | 1264.0 | 657.0 | **625.2** | N/A | 539.5 | 86.3% |
| `gate_up` `NVFP4` | 1024 | 8192 | `topk_only` | 8/128 | 1024 / 1.00 | 212.0 | **186.7** | 196.0 | N/A | 124.3 | **66.6%** |
| `down` `NVFP4` | 1 | 8 | `uniform` | 8/128 | 1 / 1.00 | 57.3 | **29.4** | 49.3 | N/A | 16.8 | **57.1%** |
| `down` `NVFP4` | 16 | 128 | `uniform` | 128/128 | 1 / 1.00 | 824.3 | 407.6 | **370.6** | N/A | 269.0 | **72.6%** |
| `down` `NVFP4` | 16 | 128 | `skewed_zipf` | 56/128 | 16 / 7.00 | 374.0 | 197.0 | **177.1** | N/A | 118.4 | **66.9%** |
| `down` `NVFP4` | 1024 | 8192 | `skewed_zipf` | 128/128 | 962 / 15.03 | 885.0 | 488.0 | **469.5** | N/A | 354.2 | **75.4%** |

### 6.2 四个必须指出的 MoE 工程细节
1. **单流 vs 8 流 2× 差距 & 真实 CPU 发射瓶颈（方法学披露）**：`NVFP4` `seq_loop` 比 `multi_stream_8` 慢 **2.0–2.2×**（因单专家只有 12–16 CTA，单流无法填满 36 SM）。但在**热缓存**测试中，`qwen3_30b_down T=16 NVFP4` 的 `multi_stream_8` 为 **474.1 µs**，反而**慢于**冷缓存的 **370.6 µs**（`ms8_graph` 正常：`382.8 µs` 热 vs `407.6 µs` 冷）——原因是冷缓存中前置的 ~300 µs L2 flush 掩盖了 CPU 连续发射 128 次 `cublasLtMatmul` 的提交开销！在真实无 flush 的动态 MoE 推理中，CPU 无法提前捕获 `ms8_graph`（因为 `m_i` 在 GPU 上动态变化），还需额外 D2H 同步路由计数。
2. **倾斜分布的 Jensen 下界区分（`Mixtral 8×7B gate_up`, `T=1024, skewed_zipf`, `maxM=721`）**：若只看合并 Roofline（`pool_lb`），`FP8 scalar` 为 `74.1%`（`3372 µs` vs `2500 µs`），但按**逐专家独立 Roofline 求和**（`sum_exp_lb = ∑ max(F_i/Peak, B_i/BW) = 3101 µs`）实为 **`91.9%`**——大部分跌幅来自“大专家计算受限 + 小专家访存受限”的固有混合瓶颈；唯有**单 Kernel 内将计算密集与访存密集专家 CTA 混排重叠的 Persistent Grouped GEMM**，理论上才可能突破 `sum_exp_lb` 逼近 `pool_lb`。
3. **`cublasGemmGroupedBatchedEx` 在大 M BF16 退化 1.94×**：`Mixtral 8×7B` `BF16` `T=1024`（`uniform` 与 `topk_only`）下，`cublas_grouped_ex` 耗时 **18,140 µs**，而 `ms8_graph` 仅 **9,341 µs**（慢 **1.94×**）。
4. **`NVFP4` 激活 `128×4` SF Padding 膨胀**（`Qwen3-30B-A3B gate_up, K=2048`）：`T=16, uniform (actE=128)` 时，真实 FP4 激活仅 `128 KB`、原始 SF 仅 `16 KB`，但按每专家 `round_up(m_i, 128)` 独立对齐后激活 SF 膨胀至 **`2048 KB`（128× SF 膨胀，是 FP4 激活本体的 16×）**；占整个 `bytes_min_active`（含权重与权重 SF）的 **~11.9%**（总 SF 占比）。

---

## 7. Qwen3-30B-A3B 16 GB 显存可行性精确核实

源码：`vram_audit.py`，配置：`qwen3_30b_a3b_config.json`，输出：`06_vram_audit.log`。

**参数精确核对**（`48` 层，`H=2048`，`E=128`，`top_k=8`，`moe_inter=768`，`Hq=32, Hkv=4, head_dim=128`，含 `q_norm`/`k_norm`，`V=151936`，**`tie_word_embeddings=false`**）：
- MoE 专家：`28,991,029,248`（**94.95%**）
- Attention Q/K/V/O：`905,969,664`（2.97%）
- Router：`12,582,912`（0.04%）；Norms：`210,944`
- `embed_tokens` + `lm_head`（未绑定）：`311,164,928 × 2 = 622,329,856`（2.04%）
- **总计：`30,532,122,624` 参数** → `× 2 B = 61,064,245,248 B`（与 HF `model.safetensors.index.json` `metadata.total_size` **完全一致**）。

**可用预算**：`15.47 GiB` 总显存 − `0.46 GiB` 桌面进程 − `0.50 GiB` 保守 CUDA 上下文/工作区/激活 ≈ **`14.51 GiB`**（无桌面 headless 约 **`14.97 GiB`**；尚未计入 PyTorch allocator 碎片与 CUDA Graph 池）。

| 量化方案（仅权重 + Scale，未含 KV Cache） | 数据 (GiB) | Scale (GiB) | 总计 (GiB) | 相对 14.51 GiB 余量 | 桌面 | Headless |
|---|---:|---:|---:|---:|:---:|:---:|
| BF16 原始 | 56.87 | 0.00 | 56.87 | -42.36 | NO | NO |
| FP8 blk128 (exp+attn) + BF16 emb/lm | 29.03 | 0.01 | 29.03 | -14.52 | NO | NO |
| MXFP8 (exp+attn) + BF16 emb/lm | 29.03 | 0.87 | 29.90 | -15.38 | NO | NO |
| NVFP4 exp + BF16 attn/emb/lm | 16.37 | 1.69 | **18.06** | -3.55 | NO | NO |
| NVFP4 (exp+attn) + BF16 emb/lm | 15.10 | 1.74 | **16.85** | -2.33 | NO | NO |
| NVFP4 (exp+attn) + MXFP4 emb/lm | 14.24 | 1.76 | **15.99** | -1.48 | NO | NO |
| MXFP4 (exp+attn) + BF16 emb/lm | 15.10 | 0.87 | **15.98** | -1.46 | NO | NO |
| MXFP4 (exp+attn+emb+lm) | 14.24 | 0.89 | **15.12** | -0.61 | NO | NO |
| W4A16 g128 (exp+attn) + BF16 emb/lm | 15.10 | 0.44 | **15.54** | -1.03 | NO | NO |
| W4A16 g128 全量 (含 emb+lm) | 14.24 | 0.44 | **14.68** | -0.17 | NO | 极紧（+0.29 GiB） |

- **KV Cache**（48 层 × 4 KV heads × 128 × 2）：每 token `96 KiB`（BF16）/ `48 KiB`（FP8）→ `4K` = `0.38 / 0.19 GiB`，`16K` = `1.50 / 0.75 GiB`，`40K` = `3.75 / 1.88 GiB`。
- **单层 128 专家占用**：BF16 `1152 MiB`、FP8 `576 MiB`、MXFP8 `594 MiB`、NVFP4 `324 MiB`、MXFP4 `306 MiB` → 单卡做 Qwen3-30B-A3B **单层/多层（如 1–30 层）内核级验证与 benchmark 绰绰有余**。
- **可完整单卡端到端运行的替代开源模型**（基于各自 HF `config.json`）：
  - **OLMoE-1B-7B**（6.92B MoE，64 专家 top-8）：NVFP4 ≈ **`3.90 GiB`**，MXFP8 ≈ **`6.83 GiB`**，BF16 ≈ **`12.88 GiB`**
  - **DeepSeek-V2-Lite**（15.7B MoE，64 路由 + 2 共享，top-6）：NVFP4 ≈ **`9.52 GiB`**
  - **Qwen3-8B**（8.19B 稠密）：NVFP4 ≈ **`5.96 GiB`**，MXFP8 ≈ **`8.99 GiB`**
  - **Qwen3-14B**（14.77B 稠密）：NVFP4 ≈ **`9.82 GiB`**，MXFP4 ≈ **`9.43 GiB`**

---

## 8. 筛选建议：进入 Phase-2 Spike 的 2 个候选方向

基于 Phase-1 实测证据，**排除**“纯稠密大 M FP16/BF16 GEMM”与“纯大 N NVFP4/MXFP8 稠密替换”（`cuBLASLt` 已达 80–98%），筛选出以下 **2 个最具潜力的候选方向**进入 Phase-2（对比相同语义的开源 SOTA 基线，确认真实优化空间）：

1. **候选 1（主推）：SM120 原生低精度（NVFP4 / MXFP4 / MXFP8）MoE Grouped GEMM + 窄 N/小 M 专用内核 + 融合量化边界**
   - *Phase-1 证据支撑*：`cuBLASLt` 在 SM120 上完全缺失 Grouped GEMM 与 `MXFP4`；`NVFP4/MXFP8` 仅提供 `128×128` 单个 tile，导致窄 N/小 M 仅 17%–42% Roofline；MoE 缺少 GPU-side shape 单次发射与异构重叠调度；`128×4` SF 在小 `m_i` 下膨胀高达 128×；动态量化在 prefill 占 25%–60%。
   - *Phase-2 必须对标的开源基线*：**`CUTLASS 4.x`（SM120 block-scaled dense & grouped examples）**、**`FlashInfer`（SM120 `mm_fp4` / `group_gemm`）**、**`Marlin`（W4A16/FP4）** 与 **`Triton`**（含端到端量化+重排与真实 GPU-side 路由）。
2. **候选 2（对照）：SM120 DeepSeek 风格细粒度 Block-Scaled FP8（`1×128 × 128×128`）GEMM / Grouped GEMM**
   - *Phase-1 证据支撑*：`cuBLASLt` 在 SM120 不支持 `VEC128/BLK128x128`；`DeepGEMM` 官方不支持 SM120；微基准证实 SM120 可通过 `QMMA.SF.16832.F32.E8` 拿到 **2048 FLOP/clk/SM（205 TFLOPS）**，若开源基线仍走 1024 FLOP/clk/SM legacy `QMMA.F32` 或 `Triton`，将存在高达 ~2× 的理论空间。
   - *Phase-2 必须对标的开源基线*：**`CUTLASS 4.x`（Example 87 系列 SM120 blockwise FP8）**、**`FlashInfer` / `Triton` FP8 block-scale**（确认它们实际跑在 ~100 TFLOPS 还是 ~170+ TFLOPS）。

---

## 9. 可复现文件清单

所有文件位于 `spike_phase1`，执行 `bash run_all.sh` 即可完整复现：
- 构建与入口：`Makefile`、`run_all.sh`
- 源码：`common.cuh`、`01_env_and_microbench.cu`、`02_support_and_correctness.cu`、`02b_extra_checks.cu`、`02c_inspect_algos.cu`、`03_bench_dense.cu`、`04_bench_quant_overhead.cu`、`05_bench_moe_grouped.cu`、`vram_audit.py`、`analyze.py`
- 原始数据与日志：[microbench_bw.csv](microbench_bw.csv)、[microbench_mma.csv](microbench_mma.csv)、`sustained_trace.csv`、[support_matrix_dense.csv](support_matrix_dense.csv)、[support_matrix_grouped.csv](support_matrix_grouped.csv)、`support_alignment.csv`、[bench_dense.csv](bench_dense.csv)、`bench_dense_ws.csv`、`bench_quant_overhead.csv`、[bench_moe_grouped.csv](bench_moe_grouped.csv)、[moe_distributions.csv](moe_distributions.csv)、[vram_audit.csv](vram_audit.csv)、`env.txt`、`analyze_full.txt`
