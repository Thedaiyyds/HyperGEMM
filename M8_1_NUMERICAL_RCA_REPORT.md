# HyperGEMM M8.1 数值正确性根因调查报告（本地 RTX 5060 Ti 实测）

- **诊断分支**：`diag/m8.1-numerical-rca`（基于 `49b315d`；`csrc/`、`python/` 与 `08ac740`/`3e10684` **零改动**，未放松任何验收阈值，未修改 M7 原始证据）
- **本地硬件与环境**：`NVIDIA GeForce RTX 5060 Ti 16 GB`（SM 12.0，Driver `595.112.07`），`vLLM 0.35.0`、`PyTorch 2.14.0+cu130`、`hypergemm==0.1.0.dev0`（非 editable wheel）
- **真实模型权重**：`Qwen/Qwen3-30B-A3B-FP8` @ `d206ba732169f29bb77fbf80fc2c4b81d4d30782`（本地按需下载 `model-00001-of-00007.safetensors`，含 `embed_tokens` 及完整真实 0–5 层权重）
- **核心结论摘要**：**在本地已验证范围内（Layer 0 与 Layers 0–5 真实权重、全部 13 个 `T` 分支边界、首/中/末行放置、整批行置换及 CUDA Graph 对照用例），未发现 CUDA Kernel、vLLM 适配层或权重加载布局的实现缺陷**。已证实 M7 数值分歧的主要来源是 **两类耦合机制**：（1）Blackwell SM120 下 vLLM 默认开启 `VLLM_USE_DEEP_GEMM_E8M0=True`，导致 **A（DeepGEMM）与 B（Triton）均使用有损 2 的幂次 `UE8M0` 激活缩放**（缩放因子按 `2^ceil(log2(scale_raw))` 向上取整至 2 的幂次，视块内极值落点带来 `1× ~ <2×` 的动态范围欠利用与步长放大，并非固定损失 1 bit 尾数；A 还额外将权重 Scale 重定量化为 `int32 UE8M0`），而 **C（HyperGEMM）保留精确 FP32 缩放**；在 Qwen3 真实第 1–3 层 `pos=0` 首 token 巨型离群激活爆发（`absmax: 1.9 → 121.5 → 760.0 → 1160.0`）时，UE8M0 导致 A/B 偏离无激活量化 FP64 参考 `+3.5% ~ +11.6%`，而 C 与参考误差仅 `0.018% ~ 0.70%`（0–1 BF16 ULP）；（2）真实 Qwen3 路由第 8/9 名 logit 分差窄至 `3.3e-4 ~ 3.5e-3`，在深层稀疏 MoE 中即使是理想量化或 1 ULP 舍入也会触发 Top-8 专家集合翻转并跨层放大。因 M8.1 本地仅覆盖 0–5 层，**6–47 层与最终 `lm_head` 的全深度验证转入 M8.2 完成**。

---

## 一、已证实（Proven Findings）

### 1. M7 原始质量数据复算与 3 组代表案例定位（Task 1）
脚本：[task1_replay_m7_quality.py](scripts/m8_1_rca/task1_replay_m7_quality.py) ｜ 原始数据：[task1_m7_quality_replay.json](docs/experiments/m8_1_rca/task1_m7_quality_replay.json)

- 使用与 `benchmarks/e2e_vllm_verify.py` 完全一致的向上取整 p95 算法，与官方 `parity_*.json` 误差 `< 1e-12`，`integrity_errors = []`（`token_ids` 对齐、位置偏移、`pos=0` 为 `None`、100% 覆盖率 576/576 均无提取缺陷）。
- 分组统计复现审查报告全部数值：去掉 4 个 `pos=1` 后，C 对 A 仍有 `mean=0.05329, p95=0.23969, max=1.10047`（5 处 `>0.5`），C 对 B 仍有 `mean=0.06261, p95=0.28886, max=1.49870`（9 处 `>0.5`）；A 与 B 共享前缀（`n=213`）上 `A vs B` 为 `mean=0.10923, max=3.13120`，且 C 两次打分完全一致（`max diff = 0.0`）。
- **三组固定代表案例（注意：均为指定目标 token 的 logprob，非 top-1 分数）**：
  - **案例 1**（`seq=0, pos=1`，前驱 `pos=0` 为 `840 'Ex'`，目标 `20772 'plain'`）：`A = -7.2877`，`B = -4.1565`，`C_fp32 = -0.8751`，`C_bf16 = -1.1023`（对照正常位置 `pos=2 ' the'`：`A=-0.704, B=-0.646, C=-0.682`）。
  - **案例 2**（B 序列 `seq=1, pos=137`，前驱 `5297 ' standard'`，目标 `5486 ' approach'`）：`B = -2.8120`，`C_fp32 = -1.3133`（`|C-B|=1.49870`），`C_bf16 = -1.1369`（对照 `pos=50 '.'`：`B=-1.043, C=-0.884`）。
  - **案例 3**（A 序列 `seq=3, pos=78`，前驱 `1489 'fl'`，目标 `13998 '_down'`，此处 A/B 前缀一致）：`A = -1.3737`，`B = -0.2057`，`C_fp32 = -0.4879`（`|C-A|=0.88587`，而 `|A-B|=1.1680` 更大），`C_bf16 = -0.5403`（对照 `pos=50 ' how'`：`A=-0.897, B=-0.965, C=-0.945`）。

### 2. 真实 Checkpoint 第 0–5 层流式复建：UE8M0 量化策略差异 + 首 token 巨型离群激活放大（Tasks 2, 3, 5）
脚本：[task2_3_real_layer0_3path.py](scripts/m8_1_rca/task2_3_real_layer0_3path.py)、[task5_stage_and_multilayer.py](scripts/m8_1_rca/task5_stage_and_multilayer.py)、[task5_vllm_adapter_and_all4.py](scripts/m8_1_rca/task5_vllm_adapter_and_all4.py)
数据：[task2_3_real_layer0_3path.json](docs/experiments/m8_1_rca/task2_3_real_layer0_3path.json)、[task5_multilayer_streaming_L0_5.json](docs/experiments/m8_1_rca/task5_multilayer_streaming_L0_5.json)、[task5_multilayer_streaming_L0_5_no_e8m0.json](docs/experiments/m8_1_rca/task5_multilayer_streaming_L0_5_no_e8m0.json)、[task5_vllm_adapter_T_and_all4_pos0.json](docs/experiments/m8_1_rca/task5_vllm_adapter_T_and_all4_pos0.json)

- **数据来源区分**：所有层权重直接解码自真实 M7 revision safetensors，进入 MoE 的激活为**本地复建**（真实 `embed_tokens` + 真实 Block-FP8 Attention + QK-RMSNorm + RoPE + `post_attention_layernorm` + `mlp.gate`）；云端运行时的实际动态批大小 `T` 与 Attention UE8M0 舍入中间张量未保存，无法逐比特复现。
- **关键源码发现（vLLM 0.35.0）**：`per_token_group_quant_fp8` 默认 `use_ue8m0 = is_deep_gemm_e8m0_used()`，在 SM120 上恒为 `True`。因此 **不仅是 Group A（DeepGEMM），连 Group B（Triton）在 M7 中也对 `a1` 与 `a2`（SwiGLU 中间激活）执行了 2 的幂次 `UE8M0` 缩放**（实际按 `2^ceil(log2(amax/448))` 向上取整，相对精确 FP32 缩放放大倍数位于 `[1.0, 2.0)`，导致动态范围随块极值位置产生可变欠利用，并非固定 1 bit 尾数损失；详见 M8.2 核实），而 **Group C（HyperGEMM）全程保留精确 FP32 缩放**。
- **真实 0–5 层 `seq=0`（14 tokens）流式对比（无激活量化 FP64 权重反量化参考 `Ref_Unquant` 与精确 FP32 块量化参考 `Ref_FP32_Blk`）**：

| 层 | `pos=0` 输出 `absmax` (`U / C / B / A`) | 同输入固定路由 `C` vs `Ref_FP32_Blk` (`pos0`) | 自然流式 `pos=0` 相对 `Ref_Unquant` (`C / B / A`，**默认 UE8M0=ON**) | 自然流式 `pos=0` 相对 `Ref_Unquant` (`C / B / A`，**`E8M0=0` 对照**) | `pos=0` 路由 8/9 分差 |
|---:|---|---:|---|---|---:|
| **L0** | `1.9 / 1.9 / 1.9 / 1.9` | `2.70e-3` | `7.48e-3` / `7.80e-3` / `1.20e-2` | `7.48e-3` / `7.57e-3` / `7.57e-3` | `0.0575` |
| **L1** | `121.5 / 122.0 / 125.5 / 126.5` | **`0.00e+0`** | **`4.16e-3`** / `3.28e-2` / `4.10e-2` | `4.16e-3` / **`4.16e-3`** / **`4.16e-3`** | `0.0247` |
| **L2** | `760.0 / 760.0 / 792.0 / 848.0` | **`7.35e-6`** | **`1.66e-4`** / **`4.21e-2`** / **`1.16e-1`** | `1.66e-4` / **`1.69e-4`** / **`1.69e-4`** | **`0.0005`** |
| **L3** | `1160 / 1152 / 1200 / 1256` | **`0.00e+0`** | **`6.89e-3`** / `3.45e-2` / `8.27e-2` | `6.89e-3` / `1.31e-4` / `1.31e-4` | `0.0033` |
| **L5** | `1160 / 1152 / 1200 / 1256` | `3.76e-3` | **`6.89e-3`** / `3.45e-2` / `8.27e-2` | `6.89e-3` / `1.34e-4` / `1.34e-4` | **`0.0003`** |

- **机制闭环（`E8M0=0` 干预验证 + 全 4 条 Prompt `pos=0` 复现）**：
  - 在 L2 `pos=0`（主专家 92 SwiGLU）上，将浮点值 `336.28` 经中间 BF16 舍入至 `336.0` 再做 UE8M0 缩放（`scale=1.0`）时，因 `336.0` 恰好落在 FP8 E4M3 `320.0`（偶尾数）与 `352.0`（奇尾数）中点而被偶舍入至 `320.00`（误差 `4.84e-2`；若无中间 BF16 舍入则向上舍入至 `352.00`，误差 `4.67%`；精确 FP32 缩放误差为 `1.84e-5`，完整分步追踪见 M8.2 报告）。关闭 `VLLM_USE_DEEP_GEMM_E8M0=0` 后，B 在 L2 `pos=0` 相对 `Ref_Unquant` 的误差下降至 `1.69e-4`（注：M8.2 进一步核实到，`E8M0=0` 时在 `T=14` 下 `A_Auto_DeepGEMM` 的 `TritonOrDeepGemmExperts` 静默回退至 `TritonExperts`，且 `TritonExperts` 自身也切换至融合的 `ops.silu_and_mul_per_block_quant`）。
  - 全部 4 条 M7 Prompt 的 `pos=0`（`tid = 840, 7985, 3838, 9190`）在 L1–L3 均爆发至 `1136–1176`，且 **4 条全部呈现 C 紧贴 `Ref_Unquant`（`0.018%–0.70%`）而 B/A 在 UE8M0 下系统性偏高 `+3.5% ~ +8.5%`**；各 Prompt 在 L3 的相对偏离排序（`seq=0` 上 `A > B >> C`；`seq=2` 最小；`seq=3` 上 `B ≥ A`）与 M7 云端 48 层 `pos=1` logprob 偏差方向高度吻合。

### 3. 多层稀疏 MoE 窄路由分差与 Top-8 专家集合翻转（Task 5）
- 真实 0–5 层中，多个 token 的第 8/9 名路由 logit 差低至 `0.0003`（L5 `pos=0`）、`0.0005`（L2 `pos=0`）、`0.0035`（L1 `pos=8`）、`0.0060`（L0 `pos=3`）。
- 即使 `Ref_FP32_Blk`（理想 FP8）相对 `Ref_Unquant` 也在 **L1 `pos=8`** 首次发生 Top-8 翻转；`C_bf16_atomic` 相对 `C_fp32_det`（同权重同缩放，仅归约精度差 `~2e-4`）在 L5 即出现 `2` 处 Top-8 翻转；B（UE8M0）在 L2/L4/L5 相对 `Ref_FP32_Blk` 分别出现 `1/2/3` 处翻转，A 在 L3/L4/L5 出现 `1/1/2` 处翻转。经 48 层累积放大后，这解释了非 `pos=1` 位置（含生成段）的跨后端分歧以及 `A vs B`、`C_bf16 vs C_fp32` 自身 Greedy 均为 `0/4` 的现象。

---

## 二、在已测试范围内未复现的假设故障模式（Not Observed Within Tested Scope）

> **边界声明**：本节结论严格限定于 M8.1 已覆盖的本地测试范围（真实 Layer 0 / Layers 0–5、13 个 `T` 分支边界、行置换与 CUDA Graph 测试），不等价于对全 48 层及在线云端 vLLM 调度器所有边界条件的穷尽排除。

1. **已测范围内的 CUDA Kernel 计算、分支与路由缺陷（未复现）**：
   - 在真实 Layer 0 权重（[task4_branch_and_perm_real_layer0.json](docs/experiments/m8_1_rca/task4_branch_and_perm_real_layer0.json)）及合成巨型离群值（[task4_branch_and_perm_synthetic.json](docs/experiments/m8_1_rca/task4_branch_and_perm_synthetic.json)）上，跨越全部 13 个 `T` 边界（`T = 1, 16, 37, 127, 128, 129, 271, 272, 527, 528, 580, 1039, 1040`，覆盖 `small_fused → general_multi_cta` 与 `BM = 16 → 32 → 64 → 128 / FC1-B`）：
     - 目标行置于首/中/末行的交叉放置差异 **`0.00e+00`**（逐比特一致）；
     - 整批随机行置换→逆置换 **`bitwise_equal = True`（`max_abs = 0.00e+00`）**；
     - `do_finalize=False` 检查 `m_offsets` 与 `token_map` 双射全部合法、0 非有限值；
     - CUDA Graph 与 Eager 在实际覆盖的 8 个 `T` 值（每种 2 类数据，共 16/26 组通过；其余 10 组未运行并标记为 `not_run`）逐比特一致；
     - 回归测试 [tests/test_m8_1_numerical_rca.py](tests/test_m8_1_numerical_rca.py)（合成数据上的 13 组 `T` 边界、行置换与 CUDA Graph 测试，对 BF16 输入使用专门的 `0.015` 诊断阈值，并非替代 `tests/ref.py` 的 `0.005` 原标准）全部通过。
   - **逐阶段拆解（Stage 0–2）**：给预量化 FP8 输入后，Layer 0 `row 0` 与 Layer 4 `row 1/2` 的 `FC1 → SwiGLU+再量化 → FC2 → det_reduce_fp32` 与独立 FP64 参考误差均为 **`0.0000e+00`**；BF16 输入时工作区 `q_out` 的 2–10/2048 字节差异已逐元素核实为 **精确 FP8 E4M3 半数中点（`k+0.5 ULP`）因 1 个 FP32 倒数 ULP（`2e-10`）产生的正常偶舍入差异**，未观察到异常错误。
2. **已测范围内的 vLLM 权重加载布局与适配层缺陷（未复现）**：
   - 通过真实 `RoutedExperts.weight_loader` 加载的 `w13`（`[gate, up]`）、`w2`、`w13_weight_scale_inv`、`w2_weight_scale_inv` 与原始 safetensors **100% 逐字节一致**；
   - `expects_unquantized_inputs=True`（无 vLLM 侧 UE8M0 预量化）、`renormalize=True`、`apply_router_weight_on_input=False`、`TopKWeightAndReduceNoOP`（无重复或漏乘路由权重）均已核实；
   - 在真实 Layer 0 权重上跨越 `T ∈ {1, 16, 37, 127, 128, 129, 271, 272, 527, 528, 580}`，真实 vLLM `HyperGemmFusedMoEExperts` 与直接调用 `hypergemm.fused_moe_fp8` **全部 `bitwise_equal = True`（`max_abs = 0.00e+00`）**。
3. **M7 验证器提取与索引偏移缺陷（在 576 位置复算中未发现）**：Task 1 核实 576 位置零缺失、零错位，与官方 `parity_*.json` 误差 `< 1e-12`。

---

## 三、未解决（Remaining Gaps & Minimal Cloud Capture Plan）

1. **6–47 层与最终 `lm_head` 未在本地验证**：本地 16 GB 显存与单分片缓存仅覆盖真实 0–5 层，因此 **尚不能仅凭 0–5 层直接断言 48 层 `lm_head` 后 C 的 `-0.8751` 必然比 A/B 更接近 48 层无量化真值**，也不能 100% 排除 6–47 层权重分布或真实在线调度下极罕见边界行为。
2. **缺少同语义 48 层基线对照（`B_triton` + `VLLM_USE_DEEP_GEMM_E8M0=0`）**：M7 云端 A/B 均在 SM120 默认 `UE8M0=True` 下运行，因此 M7 的严格 Parity 失败混杂了「跨量化语义差异（UE8M0 vs FP32）」与「48 层路由放大」。
3. **最小云端采集方案（已准备脚本，未启动任何付费实例）**：
   - 脚本：[scripts/m8_1_rca/cloud_capture_minimal_tensors.py](scripts/m8_1_rca/cloud_capture_minimal_tensors.py)
   - 若后续再租大显存 SM120 卡，仅需采集 3 条固定案例（`case1/case2/case3`）在 **Layers `[0, 1, 2, 3, 23, 47]`** 的目标位置 `moe_in / moe_out / top9_logits / top9_ids` 与最终 `target_logprob + top16_logprobs`（单次 `< 5 MB`），并直接对比 `C_hypergemm_fp32_det` 与 **`B_triton (VLLM_USE_DEEP_GEMM_E8M0=0)`** 及无激活量化参考，即可一次性完成 48 层终判。

---

## 四、后续处理建议（不放宽原阈值）

- **不修改 CUDA Kernel**：在 M8.1 本地已测范围内未发现内核或适配层缺陷，保持 `csrc/` 与 `python/` 冻结；全 48 层及 `lm_head` 的进一步验证在 M8.2 中完成。
- **保留 M7 失败记录并区分评估维度**：后续公开文档应如实保留 M7 相对 UE8M0 默认后端的严格 Parity 失败结果，同时区分「算子精确 FP32 契约正确性（已通过）」「同语义 FP32 后端一致性（待云端 `E8M0=0` 对照）」「跨 UE8M0 后端差异」与「下游任务质量」。
