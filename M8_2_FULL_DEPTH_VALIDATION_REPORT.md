# HyperGEMM M8.2 全 48 层数值正确性验证报告（本地 RTX 5060 Ti 流式重建）

- **诊断分支**：`diag/m8.2-full-depth-validation`（基于 M8.1 `6edae83`；`csrc/`、`python/`、`benchmarks/`、`tests/ref.py` 与 `08ac740`/`3e10684` **零改动**；未修改 M7 原始验收门槛；未修改 M7 原始证据；未执行性能优化、未租卡、未合并或发布）
- **本地硬件与可行性实测**：`NVIDIA GeForce RTX 5060 Ti 16 GB`（SM 12.0，Driver `595.112.07`），`14 GiB` 主存（可用 `9.4 GiB`），`/` 分区 `226 GiB`（下载全 7 个 safetensors 分片共 `30.22 GiB` 后剩余 `18 GiB`）。通过 `safetensors` 多分片按需 mmap（`max_open_shards=2`）与逐层加载/释放 GPU 权重，**成功在本地免租卡完成完整 48 层 + `model.norm` + `lm_head`（词表 `151,936`）流式验证**：
  - `Pass 1 (VLLM_USE_DEEP_GEMM_E8M0=1)`：6 后端 × 8 序列（`1,160` tokens）× 3 模式，总耗时 **`142.1 s`**，峰值显存 **`3.40 GiB`**；
  - `Pass 2 (VLLM_USE_DEEP_GEMM_E8M0=0，独立干净子进程)`：`B_Triton_UE8M0_OFF` × 8 序列 × 3 模式，总耗时 **`56.3 s`**，峰值显存 **`2.01 GiB`**；
  - `model.norm + lm_head` 全词表分析：`< 10 s`。总计算时间 **`3 分 36 秒`**。
  - **原设计契约补测（`tests/ref.py::ref_fused_moe_fp32`，复核 Pass 1 全部 48 层缓存 `ref_canonical_L48`）**：总耗时 **`5 分 49 秒`**，另加同进程 `HyperGemmFusedMoEExperts` 适配层 vs 直接 `hypergemm.fused_moe_fp8` 逐比特核对（`L0/L4/L29`）。
- **真实模型权重**：`Qwen/Qwen3-30B-A3B-FP8` @ `d206ba732169f29bb77fbf80fc2c4b81d4d30782`（与 M7 云端完全一致，7/7 safetensors 分片齐备）。
- **核心结论摘要**：
  1. **原设计精度契约实测结果（`tests/ref.py::ref_fused_moe_fp32`，`rel_l2 <= 0.005` 且 `cos >= 0.9999`）**：复用 M8 Pass 1 全部 48 层 `ref_canonical_L48` 缓存与真实 checkpoint 权重，直接对照未修改的原始 `tests/ref.py::ref_fused_moe_fp32`，**默认 `fp32_det` 路径在全 48/48 层及全 384/384 条单序列上 100% 达标**（层整体 `rel_l2` 范围 **`0.001464–0.002332`**，均值 **`0.002224`**，最差层 `L33 = 0.002332`、`min cos = 0.99999728`；最差单序列 `L03 B_seq1 = 0.002937`）；设备端 BF16 动态量化与 `tests/ref.py::quant_fp8_1x128` 在全部 48 层 **`max_abs = 0.0`（逐比特一致）**；同进程 `HyperGemmFusedMoEExperts` 适配层与直接 `hypergemm.fused_moe_fp8` 在 `L0/L4/L29` 上 **`bitwise_equal = True`（`max_abs = 0.0`）**。此前 M8 `Ref_BlockFP8` 下 42/48 层超出 `0.005`（均值 `0.006905`，最差 `L29 = 0.009173`）实测查明源自两套参考函数的实现差异——主导项为 `task4_branch_and_perm.py` 使用 Python 标量 `448.0 / denom` 而非 `tests/ref.py` 的 FP32 张量常量除法，造成约 `55%` 的 scale 块（`10,206/18,560`）产生 1-ULP 漂移并翻转每层约 `1,861` 个 E4M3 量化中点（详见第零节）。
  2. **全 48 层跨后端单层对照（相对 M8 `Ref_BlockFP8`，0 非有限值）**：在全部 48 层 × 1,160 真实 token（`55,680` token-layers）同输入同路由对照下，`C_HyperGEMM_fp32_det` 是五条被测 GPU 实现中 **48/48 层相对 `Ref_BlockFP8` 的 `rel_l2` 最低**的实现（均值 `6.90e-3`，最差 `L29 = 9.17e-3`，`min cos = 0.99995793`），低于 `B_Triton_UE8M0_OFF`（`1.13e-2`）、`B_Triton_UE8M0_ON`（`4.40e-2`）与 `A_DeepGEMM_UE8M0_ON`（`5.41e-2`）。
  3. **`pos=1` 巨幅差异（案例 1 及全部 4 条 Prompt）的 48 层观察与机制解释**：在真实 `Qwen3-30B-A3B-FP8` 中，首 token `pos=0` 的隐藏态 `absmax` 在 `L1–L3` 升至 `1160.0`，沿 `L3–L45` 保持在 `1152–1160` 平台，随后在 `L46–L47` 回落至 `78.5`。`UE8M0` 在 `L1–L3` 将该峰高估至 `1200 / 1256`（`+40 ~ +96`），至 `L47` 残余 `absmax` 为 `147.0 / 202.0`（相对 `Ref_HighPrec` `rel_l2` 达 `48.4% / 83.4%`），这与 L46–L47 发生大幅相消放大的机制解释一致（注：已归档的逐层 `absmax` 不包含通道编号、符号及 Attention/MoE 拆分，详见第三节说明）。相对独立高精度无激活量化参考 `Ref_HighPrec`（案例 1 真值 **`-0.6498`**）：`Ref_BlockFP8`（`-0.3829`）、`C_HyperGEMM_fp32_det`（`-0.3584`）、`B_Triton_UE8M0_OFF`（`-0.7788`）全部命中 Top-1（`'plain'`，rank 0）；而 `B_Triton_UE8M0_ON`（`-3.3851`，rank 3，KL `1.49`）与 `A_DeepGEMM_UE8M0_ON`（`-6.7878`，rank 66，KL `4.25`）显著偏离（固定路由下亦跌至 `-2.9632` / `-5.4473`）。
  4. **A / B 两套续写（各 576 评分位置）的自然路由与固定路由表现**：
     - 相对 `Ref_HighPrec`（自然路由），`C_HyperGEMM_fp32_det` 在两套续写上均取得低于两个 `UE8M0=ON` 后端的 KL（A 组 `0.003397` vs `0.014703 / 0.019050`；B 组 `0.004392` vs `0.014744 / 0.021896`）。与关闭 E8M0 的 `B_Triton_UE8M0_OFF` 相比，**两者各有一组 KL 领先**（A 组 `C` `0.003397 < 0.003680`，B 组 `Triton OFF` `0.004048 < 0.004392`），A 组 Top-1 优势（`97.92%` vs `97.74%`）仅相当于多对齐 **1 个位置（/576）**。当前样本量不足以声称整体模型质量提升，也不应将 KL 比值表述为准确率提升倍数。
     - 将 M7 实际 Teacher-Forcing 三条线（`benchmarks/e2e_vllm_verify.py:184–186,1061–1063`：**`mean <= 0.05, p95 <= 0.15, max <= 0.50`**）用作本地诊断参考：固定路由下 `C_det vs Ref_BlockFP8` 在 A/B 两组均满足这三条线；开启自然路由后，`C_det vs Ref_BlockFP8` 在 A 组（`0.03340 / 0.15546 / 0.53946`）与 B 组（`0.03627 / 0.16898 / 0.56026`）均在 `p95` 和 `max` 超线，`C_det vs Ref_HighPrec` 在 B 组（`p95=0.16151, max=0.52045`）也超线，支持 48 层稀疏路由放大效应（注：固定路由同时固定了路由权重，不能将全部增量归因于专家集合翻转）。
  5. **本地流式重建与云端真实 vLLM 的边界区分**：本地 48 层流式严格固定了非 MoE 路径（FP32 反量化 `q/k/v/o_proj` + FP32 因果 Attention + FP32 `lm_head`），因此与云端真实 vLLM（运行 FP8 动态量化 Attention Linear、PagedAttention/FlashAttention 与 CUDA Graph）存在可测量的非 MoE 残差（同为 HyperGEMM 时 A 组绝对差均值 **`0.05073`**、p95 **`0.22997`**），**不能将本地重建直接等同于云端完整 vLLM 端到端验证**。

---

## 零、原设计契约补测：未修改 `tests/ref.py` vs M8 `Ref_BlockFP8`（全 48 层 & 同进程适配层核对）

### 1. 两套参考函数的五项结构差异

原设计文档 [`docs/superpowers/specs/2026-12-17-hypergemm-sm120-fp8-design.md`](docs/superpowers/specs/2026-12-17-hypergemm-sm120-fp8-design.md)（第 164 行）与 [`tests/test_fused_moe.py`](tests/test_fused_moe.py) 规定：默认 `fp32_det` 路径对原始 `tests/ref.py::ref_fused_moe_fp32` 应满足 `rel_l2 <= 0.005` 且 `cos >= 0.9999`。而在 M8.2 归档的 `same_input_per_layer` 结果中，相对 M8 向量化参考 `Ref_BlockFP8`，`C_HyperGEMM_fp32_det` 仅有 6/48 层（`L0/1/2/3/21/47`）小于 `0.005`，其余 42 层位于 `0.00505–0.00917`（均值 `0.006905`，最差 `L29 = 0.009173`）。

直接核查源码可确认两套参考存在五项差异：

| 比较点 | 原 [`tests/ref.py`](tests/ref.py)（`L9–29, 87–146`） | M8 `Ref_BlockFP8`（[`task4_branch_and_perm.py`](scripts/m8_1_rca/task4_branch_and_perm.py) `L33–53` + [`run_full_48layer_validation.py`](scripts/m8_2_validation/run_full_48layer_validation.py) `L309–326`） |
|---|---|---|
| 动态量化 | `c448 = torch.tensor(448.0, dtype=torch.float32)` 显式 FP32 张量除法（与 `nvcc` 非 fast-math IEEE `div.rn.f32` 一致，源码专门注释 1-ULP 风险） | Python 标量表达式 `448.0 / denom` 与 `denom / 448.0`，与 `div.rn.f32` 在约 55% 的 scale 块上相差 1 FP32 ULP |
| 矩阵乘法 | 按 `K=128` 分块做 FP64 点积后乘缩放系数 | 先整体 FP64 反量化再做 FP64 矩阵乘法 |
| SwiGLU | `F.silu(gate) * up` | 显式 `gate / (1 + exp(-gate)) * up` |
| 单专家 FC2 输出 | 转 FP32 后做 FP32 加权 | 先转 BF16 再转 FP32 加权 |
| 归约顺序与比较输出 | 按 Top-k 槽位顺序累加，返回 **FP32** | 按专家编号分组累加，归档比较取 **BF16** 版本 |

### 2. 全 48 层实测结果（复用 M8 Pass 1 `ref_canonical_L48` 缓存与真实权重）

使用复核脚本 [`scripts/m8_2_validation/check_hypergemm_m8.py`](scripts/m8_2_validation/check_hypergemm_m8.py)（`--gpu` 模式）复用 M8 Pass 1 `ref_canonical_L48` 缓存，先对 `L0 / L4 / L29`（分别对应达标、首个越线、M8 最大误差层）执行对照，验证无异常后补齐全部 48 层（`48 × 1,160` tokens = `48` 层 × `8` 序列 = `384` 条单序列）。完整逐层明细归档于 [`original_ref_contract_48layers.jsonl`](docs/experiments/m8_2_validation/original_ref_contract_48layers.jsonl)：

| 层 | `kernel vs tests/ref.py` (`rel_l2` / `cos`) | `kernel vs M8 Ref_BlockFP8` (`rel_l2`) | 两参考彼此 `reference_drift` (`rel_l2`) | 原参考预量化输入 `prequant vs orig` (`rel_l2`) | `bf16_in vs prequant` `max_abs` | `q1` 翻转元素数 / `s1` 变化块数（总 `18,560` 块） | 与归档一致 / 原契约达标（层 & 8 序列） |
|---|---:|---:|---:|---:|---:|---:|---|
| **`L00`**（M8 达标） | **`0.002035`** / `0.99999793` | `0.003061` | `0.003294` | `0.002035` | **`0.0`** | `1,786` / `10,259` | `True` / **`PASS`（8/8）** |
| **`L04`**（M8 首越线） | **`0.002239`** / `0.99999749` | `0.007017` | `0.007071` | `0.002239` | **`0.0`** | `1,967` / `10,211` | `True` / **`PASS`（8/8）** |
| **`L29`**（M8 最差） | **`0.002290`** / `0.99999738` | `0.009173` | `0.009195` | `0.002290` | **`0.0`** | `2,151` / `10,371` | `True` / **`PASS`（8/8）** |
| **`L33`**（原契约最差） | **`0.002332`** / `0.99999728` | `0.005054` | `0.005377` | `0.002332` | **`0.0`** | `2,117` / `10,347` | `True` / **`PASS`（8/8）** |
| **`L01`**（原契约最小） | **`0.001464`** / `0.99999893` | `0.000488` | `0.001528` | `0.001464` | **`0.0`** | `1,766` / `10,210` | `True` / **`PASS`（8/8）** |
| **`L47`**（末层） | **`0.001868`** / `0.99999826` | `0.002493` | `0.002798` | `0.001868` | **`0.0`** | `1,823` / `10,192` | `True` / **`PASS`（8/8）** |
| **全 48 层汇总** | **min `0.001464` / mean `0.002224` / max `0.002332`**<br>**min cos `0.99999728`** | min `0.000111` / mean `0.006905` / max `0.009173` | min `0.001528` / mean `0.007070` / max `0.009195` | 与 BF16 输入 **48/48 逐比特一致** | **`0.0`（0/48 非零）** | `q1`: `1,661–2,192`（均值 `1,861.2`）<br>`s1`: `9,883–10,536`（均值 `10,206.5`） | **48/48 匹配归档**<br>**48/48 层 & 384/384 序列 PASS** |

- **最差单序列（384 序列中）**：`L03 B_seq1` `rel_l2 = 0.002937`（`cos = 0.99999997`）；最低 `cos` 单序列：`L33 A_seq0` `cos = 0.99999709`（`rel_l2 = 0.002413`），均留有充足余量低于 `0.005` / 高于 `0.9999`。
- **关键因果确认**：
  1. `bf16_in_vs_prequant max_abs = 0.0`（全 48/48 层），证明 HyperGEMM 设备端 `quant_1x128_bf16_kernel` 与原始 `tests/ref.py::quant_fp8_1x128` 在全部 `48 × 1,160 × 2,048` 真实激活元素上**逐比特完全一致**。
  2. `kernel_vs_M8`（均值 `0.006905`，最差 `L29 = 0.009173`）几乎完全由 `reference_drift`（均值 `0.007070`，最差 `L29 = 0.009195`）解释——即 M8 `Ref_BlockFP8` 中标量 `448.0 / denom` 引入的 1-ULP 量化中点偏移（每层翻转约 `1,861` 个 E4M3 值），而非内核精度超标。
  3. 注：`L01 / L02` 上 `kernel_vs_M8` 略小于 `kernel_vs_original`（如 `L01: 0.000488 vs 0.001464`），是因为这两层 `pos=0` 巨型输出在 BF16 舍入下的主导误差在 `BF16 vs BF16`（M8）比较中抵消，而在 `BF16 vs FP32`（原 `tests/ref.py`）比较中被如实计入（且仍远低于 `0.005`）。

### 3. 同进程真实 vLLM 适配层 vs 直接调用逐比特核对（`L0 / L4 / L29`）

在同进程中用完全相同的 `ref_canonical_L48` 输入张量与权重分别执行真实 vLLM `HyperGemmFusedMoEExperts`（`fp32_det, deterministic=True`）与直接 `hypergemm.fused_moe_fp8(...)`（`L0, L4, L29` 各 `1,160` 行），结果归档于 [`adapter_vs_direct_L0_L4_L29.json`](docs/experiments/m8_2_validation/adapter_vs_direct_L0_L4_L29.json)：

- **`L00`**：`adapter_vs_direct_bitwise_equal = True`，`max_abs = 0.0`
- **`L04`**：`adapter_vs_direct_bitwise_equal = True`，`max_abs = 0.0`
- **`L29`**：`adapter_vs_direct_bitwise_equal = True`，`max_abs = 0.0`

---

## 一、实验配置、对照体系与可复现工件

- **脚本与自动化测试**：
  - 第 5 项技术核实脚本：[`scripts/m8_2_validation/audit_req5_ue8m0_and_paths.py`](scripts/m8_2_validation/audit_req5_ue8m0_and_paths.py)
  - 48 层流式前向引擎：[`scripts/m8_2_validation/run_full_48layer_validation.py`](scripts/m8_2_validation/run_full_48layer_validation.py)
  - 最终 RMSNorm / `lm_head` / KL / Top-k / 云端对比分析：[`scripts/m8_2_validation/analyze_48layer_results.py`](scripts/m8_2_validation/analyze_48layer_results.py)
  - 原设计契约复核与离线归档审计脚本：[`scripts/m8_2_validation/check_hypergemm_m8.py`](scripts/m8_2_validation/check_hypergemm_m8.py)
  - 回归测试套件：[`tests/test_m8_2_full_depth_validation.py`](tests/test_m8_2_full_depth_validation.py)（区分 `@pytest.mark.archive` 离线归档检查与 `@pytest.mark.vllm` / `@pytest.mark.snapshot` 可选集成测试）
- **原始实验数据**：
  - [`docs/experiments/m8_2_validation/req5_ue8m0_and_paths_audit.json`](docs/experiments/m8_2_validation/req5_ue8m0_and_paths_audit.json)（`27 KB`）
  - [`docs/experiments/m8_2_validation/full48_layers_e8m0_on.json`](docs/experiments/m8_2_validation/full48_layers_e8m0_on.json)（`6.2 MB`，公开脱敏副本）
  - [`docs/experiments/m8_2_validation/full48_layers_e8m0_off.json`](docs/experiments/m8_2_validation/full48_layers_e8m0_off.json)（`1.4 MB`，公开脱敏副本）
  - [`docs/experiments/m8_2_validation/full48_logits_and_parity.json`](docs/experiments/m8_2_validation/full48_logits_and_parity.json)（`570 KB`）
  - [`docs/experiments/m8_2_validation/original_ref_contract_48layers.jsonl`](docs/experiments/m8_2_validation/original_ref_contract_48layers.jsonl)（`82 KB`，48 层原 `tests/ref.py` 复测明细）
  - [`docs/experiments/m8_2_validation/adapter_vs_direct_L0_L4_L29.json`](docs/experiments/m8_2_validation/adapter_vs_direct_L0_L4_L29.json)（同进程适配层 vs 直接调用逐比特核对）
- **归档脱敏与 M7 输入可复现说明**：
  - 为移除本地绝对路径，公开仓库中 `full48_layers_e8m0_{on,off}.json` 仅将单行元数据 `"final_hidden_pt"` 替换为 `<REDACTED_SCRATCH>/final_hidden_e8m0_{on,off}_L48.pt`，全部数值指标未作任何改动；未修改私有原件保留于仓库外：
    - `full48_layers_e8m0_on.json`：私有原件 SHA-256 `f9e5e7a22e8595902c94a5301ce84c91e4a96ff4d885a10b7fdf65615022ab60` → 公开脱敏副本 `d8fad3e7cef930d72223f1ae1f32efc38deaf8c651faa1c74078df0740a49267`
    - `full48_layers_e8m0_off.json`：私有原件 SHA-256 `d449719db4b537140e3ac8a5235da9f61a2bf10f504981fc58a37ccc12d1b78a` → 公开脱敏副本 `8d382be95af3a2df9b1cfd72b2c1ee7750a005e9b0f8de9256ec23a7888fb093`
  - **M7 输入来源与校验值**：4 条质量评测提示词 `prompts_quality.json` 由 [`benchmarks/e2e_vllm_qwen3.sh`](benchmarks/e2e_vllm_qwen3.sh)（第 88–103 行）确定性生成（SHA-256 `70bc748d6b690cb1593f13154a9e04134823185ec24b92914be32dee44235760`）；M7 云端续写序列 `tf_A_native_auto.json`（SHA-256 `0f8c3cab6f3e79efff8620488bd46544c7f72c139952a31acb1d2185bcda6eaa`）与 `tf_B_triton.json`（SHA-256 `4d02c8ca797c14735dd38c375d1b9b7d8d8f2fda3db3a6d43c6837affdf5b9f3`）以及云端 Stage 5b 全模型采集脚本 `profile_fullmodel_nsys.py` 归档于独立发布的 M7 证据包，复跑 M8.2 脚本时需通过 `HYPERGEMM_QWEN3_SNAPSHOT_DIR` 与 `HYPERGEMM_M7_QUALITY_DIR`（或 `--snapshot-dir` / `--quality-dir`）传入本地路径。
- **评测序列（完整固定前缀，独立因果 Attention）**：直接加载自 M7 原始 TF 序列，共 **8 条完整序列（`1,160` tokens）**：
  - `A_seq0..3`（长度 `142, 141, 152, 145`，共 `580` tokens / `576` 预测位）：完整覆盖 **4 条原始 Prompt**、**案例 1**（`A_seq0 pos=1`）、**案例 3**（`A_seq3 pos=78`，完整 78-token 因果前缀）及全部 576 个 `C vs A` 位置。
  - `B_seq0..3`（长度 `142, 141, 152, 145`，共 `580` tokens / `576` 预测位）：完整覆盖 **案例 2**（`B_seq1 pos=137`，完整 137-token 因果前缀）及全部 576 个 `C vs B` 位置。
- **7 组对照后端（每层非 MoE 路径 100% 相同）**：
  1. `Ref_HighPrec`：独立高精度 FP64 参考，保留原始 checkpoint FP8 权重按 `weight_scale_inv` 精确反量化，**无激活 FP8 量化**，FP64 矩阵乘/SwiGLU/加权归约，MoE 输出转 BF16（衡量同一 FP8 权重条件下的激活量化与实现差异）。
  2. `Ref_BlockFP8`：M8 向量化 Block-FP8 参考（1×128 动态 FP8 E4M3 量化、FP64 权重反量化后矩阵乘、FP32 SwiGLU、专家内 BF16 后 FP32 加权归约；与原始 `tests/ref.py` 的差异详见第零节）。
  3. `C_HyperGEMM_fp32_det`：真实 vLLM `HyperGemmFusedMoEExperts`（`fp32_det, deterministic=1`）。
  4. `C_HyperGEMM_bf16_atomic`：真实 vLLM `HyperGemmFusedMoEExperts`（`bf16_atomic, deterministic=0`）。
  5. `B_Triton_UE8M0_ON`：真实 vLLM `TritonExperts`（`VLLM_USE_DEEP_GEMM_E8M0=1`，SM120 默认）。
  6. `B_Triton_UE8M0_OFF`：真实 vLLM `TritonExperts`（独立干净子进程 `VLLM_USE_DEEP_GEMM_E8M0=0`）。
  7. `A_DeepGEMM_UE8M0_ON`：真实 vLLM `TritonOrDeepGemmExperts`（`VLLM_USE_DEEP_GEMM_E8M0=1`，已在 L0/L23/L47 核实 `selected_impl_seq0_T142 = DeepGemmExperts`、`w13s_dtype = int32`，为 SM120 上 DeepGEMM 唯一真实支持配置）。

---

## 二、第 5 项关键技术核实（UE8M0 舍入方向、336.28 → 320.00、E8M0=0 路径切换）

完整源码追踪与实机探针数据见 [`docs/experiments/m8_2_validation/req5_ue8m0_and_paths_audit.json`](docs/experiments/m8_2_validation/req5_ue8m0_and_paths_audit.json)。

### 1. UE8M0 实际舍入方向、调用链与真实 Scale
- **实际舍入方向为严格向上取整（`ceil`）**：`scale_ue8m0 = 2^ceil(log2(scale_raw)) >= scale_raw`。已对 vLLM `0.35.0` 全部四条实际路径逐一实测核实：
  - **Triton `a1`（`E8M0=1`）**：`QuantFP8 → per_token_group_quant_fp8(use_ue8m0=None → True) → torch.ops._C.per_token_group_fp8_quant(..., use_ue8m0=True)`（`ceil`）。
  - **Triton `a2`（`E8M0=1`）**：`TritonExperts.apply` `else` 分支 → `torch.ops._C.silu_and_mul`（写 **BF16 中间张量** `intermediate_cache2`）→ `moe_kernel_quantize_input` → `torch.ops._C.per_token_group_fp8_quant(..., use_ue8m0=True)`（`ceil`）。
  - **DeepGEMM `a1 / a2`（`E8M0=1`）**：`torch.ops._C.per_token_group_fp8_quant_packed`（`ceil`，打包为 `int32` 偏置指数 `exp+127`）与 `silu_mul_quant_fp8_packed_triton`（`fp8_utils.py:211` 显式执行 `y = y.to(tl.bfloat16).to(tl.float32)` 后再做 `tl.ceil(tl.log2(scale_raw))`）。
  - **DeepGEMM 权重重定量化**：`prepare_fp8_moe_layer_for_deepgemm → requant_weight_ue8m0_inplace → per_block_cast_to_fp8(..., use_ue8m0=True) → _ceil_to_ue8m0`（`2^ceil(log2(x_amax/448))`）。
- **发现 vLLM 文档字符串错误**：`vllm/.../fp8_utils.py:552` 的 docstring 误写为 *"round each scale down to a power of two"*，与所有实际 C++/Triton 实现相反。
- **严谨误差表述（修正 M8.1 措辞）**：UE8M0 将 `scale_raw = amax / 448` 向上取整至 2 的幂次，引入的缩放放大因子 `r = scale_ue8m0 / scale_raw ∈ [1.0, 2.0)` **随块内极值在二进制八度 `(2^k, 2^(k+1)]` 中的位置连续变化**——当 `scale_raw` 接近 2 的幂次时额外损失趋近 0，刚越过 2 的幂次时动态范围欠利用逼近 2×（最大相当于量化步长加倍、动态范围少用接近 1 个二进制指数档位），**不应表述为“固定损失 1 bit 尾数”**。真实 Layer 2 `pos=0` `a1` 16 个块实测放大比 `r` 分布在 `1.00× ~ 1.98×`，`a2`（专家 92 块 0）`raw_scale = 0.75075 → UE8M0 = 1.0`（`r = 1.332×`，打包指数字节 `127`）。

### 2. `336.28 → 320.00` 是否存在中间 BF16 舍入？
- **结论：是，明确存在中间 BF16 舍入**（已写入自动化测试 [`tests/test_m8_2_full_depth_validation.py`](tests/test_m8_2_full_depth_validation.py) 锁定复现）：
  - 若直接从 **FP32 `336.28`** 做 UE8M0 量化（`scale = 1.0`），`336.28` 严格高于 FP8 E4M3 相邻格点 `320.0`（`0x72`，偶尾数）与 `352.0`（`0x73`，奇尾数）的中点 `336.0`，因此 **无 BF16 中间舍入时 UE8M0 将 `336.28` 向上舍入为 `352.00`（`+4.67%`）**；
  - 当先经过 **BF16 舍入**（`[256, 512)` 区间 BF16 ULP = `2.0`）时，`BF16(336.28) = 336.0`，恰好落于 `320.0` 与 `352.0` 的**精确中点**，IEEE 偶舍入规则将其**向下拉至 `320.00`（`-4.84%`）**；
  - 在真实 Layer 2 `pos=0` 专家 92 峰值通道 59 上完整追踪还表明：真实 Triton/DeepGEMM `E8M0=1` 中，不仅有 FC1 输出写 BF16（`18.602→18.625, 18.081→18.125`，使 `silu*up = 337.58 → BF16 338.0 → UE8M0 352.0`），更上游的 **`a1` UE8M0 量化本身已将 `gate/up` 推高 `+3.94%`**（`19.33 / 18.79 → swiglu 363.14 → BF16 364.0 → UE8M0 352.0`）。

### 3. 关闭 `VLLM_USE_DEEP_GEMM_E8M0=0` 是否引发其他后端切换或计算路径改变？
- **结论：是，在 SM120 上同时触发了两类关键路径变化（修正 M8.1 的单因素解读）**：
  1. **`TritonExperts` 切换了 SwiGLU+再量化 Kernel**：`triton_moe.py:668–713` 在 `not is_deep_gemm_e8m0_used()` 时，从 `E8M0=1` 的**非融合路径**（`silu_and_mul` 写 BF16 `intermediate_cache2` + `per_token_group_fp8_quant(use_ue8m0=True)`）切换为**融合路径 `ops.silu_and_mul_per_block_quant`**——经实机探针证实该融合算子保留 FP32 SwiGLU 计算与精确 FP32 scale、**不经过中间 BF16 往返**（例：`10.0, 33.5 → exact 334.9848`，融合算子反量化得 `334.9848`，而 BF16 中间路径得 `336.0000`）。
  2. **`TritonOrDeepGemmExperts`（`auto` / `deep_gemm`）发生后端静默回退或报错**：
     - 实机探针在两个代表性 token 数上观测到不同分支（vLLM 源码中 `_valid_deep_gemm` / `_select_experts_impl` 包含与 `align=128` 相关的路由条件，但本探针仅实测了 `T=14` 与 `T=144` 两点，**不据此宣称经验扫描出的精确切换阈值**）：
       - **`T = 14`**：`is_deep_gemm_e8m0_used()` 变为 `False` 且 `_valid_deep_gemm` 返回 `False`，**静默回退至 `TritonExperts`**（这解释了 M8.1 中 `T=14` 下 `A_Auto_DeepGEMM` 与 `B_Triton` 完全重合的原因）；
       - **`T = 144`**：`_select_experts_impl` 选中 `DeepGemmExperts` 后直接抛出 **`RuntimeError: Assertion error (csrc/apis/gemm.hpp:273): Unsupported architecture or scaling factor types`**。
     - 因此在 SM120 上，**DeepGEMM 仅支持 `UE8M0=1` 配置**，M8.2 的 48 层对照严格遵循该硬件支持边界。

---

## 三、全 48 层逐层轨迹、单层精度与 L46–L47 回落机制分析

### 1. 全 48 层单层同输入同路由精度（`same_input_per_layer`，`1,160` tokens × 48 层）

下表保留 M8 跨后端对照（统一对 `Ref_BlockFP8`）；`C_HyperGEMM_fp32_det` 对原设计契约 `tests/ref.py::ref_fused_moe_fp32` 的 48/48 达标结果见第零节。

| 后端 | 全 48 层均值 `rel_l2`（vs M8 `Ref_BlockFP8`） | 最差层 `rel_l2` | 最小 `cos` | 非有限值计数 |
|---|---:|---|---:|---:|
| **`C_HyperGEMM_fp32_det`** | **`6.90e-3`** | `L29: 9.17e-3` | `0.99995793` | `0` |
| `C_HyperGEMM_bf16_atomic` | `7.91e-3` | `L26: 9.97e-3` | `0.99995026` | `0` |
| `B_Triton_UE8M0_OFF` | `1.13e-2` | `L23: 1.40e-2` | `0.99990159` | `0` |
| `B_Triton_UE8M0_ON` | `4.40e-2` | `L02: 1.02e-1` | `0.99482727` | `0` |
| `A_DeepGEMM_UE8M0_ON` | `5.41e-2` | `L02: 9.06e-2` | `0.99589586` | `0` |

> 全 48 层无任何单层跳变或异常值；`C_HyperGEMM_fp32_det` 在 48/48 层中均最接近 `Ref_BlockFP8`（也在 48/48 层中均满足原 `tests/ref.py` `<= 0.005 / >= 0.9999` 契约，最差层 `L33 = 0.002332`）。

### 2. 案例 1（`pos=0`）全 48 层隐藏态演化与 L46–L47 回落观察（Fixed-Routing 48L）

| 层 | `pos=0` 输出 `absmax` (`U / C / B_OFF / B_ON / A_DG`) | `rel_l2` vs `Ref_HighPrec` (`BlkFP8 / C_det / B_OFF / B_ON / A_DG`) | 观察阶段 |
|---:|---|---|---|
| `L00` | `1.9 / 1.9 / 1.9 / 1.9 / 1.9` | `7.43e-3 / 7.48e-3 / 7.57e-3 / 7.80e-3 / 1.20e-2` | 初始层 |
| `L01` | `121.5 / 122.0 / 122.0 / 125.5 / 127.0` | `4.17e-3 / 4.16e-3 / 4.16e-3 / 3.28e-2 / 4.51e-2` | 巨型激活上升开始 |
| `L02` | `760.0 / 760.0 / 760.0 / 792.0 / 848.0` | `1.72e-4 / 1.66e-4 / 1.70e-4 / 4.21e-2 / 1.16e-1` | UE8M0 显著偏高 |
| `L03` | `1160.0 / 1152.0 / 1160.0 / 1200.0 / 1256.0` | `6.89e-3 / 6.89e-3 / 1.32e-4 / 3.45e-2 / 8.27e-2` | 峰值（`B_ON +40, A_DG +96`） |
| `L05..L45` | `1152–1160 / 1144–1152 / 1152–1160 / 1192–1200 / 1248–1256` | `~6.9e-3 / ~6.9e-3 / ~2e-4 / ~3.5e-2 / ~8.3e-2` | **42 层残差平台** |
| `L46` | `848.0 / 836.0 / 848.0 / 892.0 / 936.0` | `9.77e-3 / 1.43e-2 / 1.88e-3 / 5.22e-2 / 1.04e-1` | 巨型激活开始回落 |
| **`L47`** | **`78.5 / 78.5 / 78.0 / 147.0 / 202.0`** | **`1.14e-1 / 1.65e-1 / 1.49e-2 / 4.84e-1 / 8.34e-1`** | **末层大幅回落后相对误差放大** |

> **机制解释与证据边界**：L46–L47 的 `absmax` 回落幅度（精确缩放组 `1160 → 848 → 78.5`，回落约 `1080`；而 `UE8M0` 组 `1200/1256 → 892/936 → 147.0/202.0`，最终相对 `Ref_HighPrec` 的 `rel_l2` 放大至 `48.4% / 83.4%`）与**前层高估并在末层相消阶段残留未抵消差额（Catastrophic Cancellation）**的机制解释高度一致。需严谨说明：已记录的逐层 `absmax` 不携带通道编号和符号，也未拆分 Attention 与 MoE 的各自增量；若要严格断言同一具体通道的精确相消过程，需额外记录该通道的带符号残差及 Attention/MoE 分项增量，当前保留为与实测轨迹一致的合理解释。

### 3. 首次专家翻转与 48 层累计翻转统计（Natural-Routing 48L，`55,680` token-layers）

| 后端 | 首次相对 `Ref_HighPrec` 翻转层（及该层翻转数） | 全 48 层累计翻转（vs `Ref_HighPrec`） | 全 48 层累计翻转（vs `Ref_BlockFP8`） | 案例 1 / 案例 2 / 案例 3 首次翻转层 |
|---|---:|---:|---:|---|
| `Ref_BlockFP8` | `L01`（29） | `7,585`（`13.62%`） | `0`（`0.00%`） | `L43 / 无 / L08` |
| **`C_HyperGEMM_fp32_det`** | `L01`（35） | **`7,605`（`13.66%`）** | `8,198`（`14.72%`） | `L05 / L10 / L29` |
| `C_HyperGEMM_bf16_atomic` | `L01`（40） | `7,981`（`14.33%`） | `8,661`（`15.55%`） | `L47 / L10 / L10` |
| `B_Triton_UE8M0_OFF` | `L01`（31） | **`7,484`（`13.44%`）** | `8,118`（`14.58%`） | `L15 / L10 / L10` |
| `B_Triton_UE8M0_ON` | `L01`（48） | `9,029`（`16.22%`） | `9,954`（`17.88%`） | `L15 / L46 / L10` |
| `A_DeepGEMM_UE8M0_ON` | `L01`（50） | `10,309`（`18.51%`） | `10,798`（`19.39%`） | `L09 / L10 / L08` |

> 即使 `Ref_BlockFP8` 相对 `Ref_HighPrec` 也在 `L01`（如 `A_seq0 pos=8`，第 8/9 名路由分差仅 `0.00376`）首次翻转，48 层累计翻转达 `13.62%`；`C_HyperGEMM_fp32_det`（`13.66%`）与 `B_Triton_UE8M0_OFF`（`13.44%`）处于同一水平，而 `UE8M0` 将翻转率推高至 `16.22% / 18.51%`。

---

## 四、最终 `lm_head` Logits、Target Logprob、KL 散度与 Top-k 一致性

### 1. 三个异常案例 + 全部四条 Prompt `pos=1`（Natural-Routing 48L，附 Fixed-Routing 与云端 M7 对照）

| 位置（目标 token） | `Ref_HighPrec`（参考） | `Ref_BlockFP8` | `C_HyperGEMM_fp32_det` | `C_HyperGEMM_bf16` | `B_Triton_UE8M0_OFF` | `B_Triton_UE8M0_ON` | `A_DeepGEMM_UE8M0_ON` | 云端 M7 实测（`A / B / C_det`） |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **案例 1** `A_seq0 pos=1` (`'plain'`) | **`-0.6498`** (r0) | `-0.3829` (r0, KL `0.072`) | **`-0.3584`** (r0, KL `0.089`) | `-0.4073` (r0) | **`-0.7788`** (r0, KL `0.015`) | **`-3.3851`** (r3, **KL `1.49`**) | **`-6.7878`** (r66, **KL `4.25`**) | `-7.288 / -4.157 / -0.875` |
| *(案例 1 Fixed-Routing 48L)* | *`-0.6498`* | *`-0.4782`* | *`-0.4187`* | *`-0.6137`* | *`-0.6403`* | ***`-2.9632`*** *(KL `1.22`)* | ***`-5.4473`*** *(KL `3.25`)* | *—* |
| **Prompt 1** `A_seq1 pos=1` (`264`) | **`-0.5166`** (r0) | `-0.5193` (r0) | **`-0.5329`** (r0, KL `3e-4`) | `-0.5472` (r0) | **`-0.5457`** (r0, KL `7e-4`) | **`-1.6037`** (r1, KL `0.65`) | **`-1.6510`** (r1, KL `0.68`) | `-1.640 / — / -0.608` |
| **Prompt 2** `A_seq2 pos=1` (`374`) | **`-0.2598`** (r0) | `-0.2784` (r0) | **`-0.2763`** (r0, KL `1.6e-3`) | `-0.2761` (r0) | **`-0.2835`** (r0, KL `1.9e-3`) | **`-0.5647`** (r0, KL `0.16`) | **`-0.5935`** (r0, KL `0.17`) | `-0.685 / — / -0.290` |
| **Prompt 3** `A_seq3 pos=1` (`5612`) | **`-4.6356`** (r4) | `-4.2464` (r4) | **`-4.2796`** (r4, KL `1.8e-3`) | `-4.3323` (r4) | **`-4.5349`** (r4, KL `4e-4`) | **`-6.7020`** (r72, KL `1.01`) | **`-6.5277`** (r52, KL `0.66`) | `-6.542 / — / -4.706` |
| **案例 2** `B_seq1 pos=137` (`' approach'`) | **`-0.6439`** (r0) | `-1.0378` (r1) | **`-0.7692`** (r1, KL `7.7e-3`) | `-0.6876` (r0) | **`-0.6734`** (r0, KL `5e-4`) | `-0.9442` (r1, KL `0.038`) | **`-2.3314`** (r1, KL `0.58`) | `— / -2.812 / -1.313` |
| **案例 3** `A_seq3 pos=78` (`'_down'`) | **`-0.2637`** (r0) | `-0.4762` (r0) | **`-0.3072`** (r0, KL `3.5e-3`) | `-0.4075` (r0) | **`-0.3225`** (r0, KL `8.2e-3`) | `-0.2174` (r0, KL `4.9e-3`) | `-0.3168` (r0, KL `8.9e-3`) | `-1.374 / -0.206 / -0.488` |
| **正常对照** `A_seq0 pos=2` (`' the'`) | **`-0.6474`** (r0) | `-0.6257` (r0) | **`-0.6471`** (r0, KL `3e-4`) | `-0.6437` (r0) | `-0.6363` (r0) | `-0.6599` (r0) | `-0.6739` (r0) | `-0.704 / -0.646 / -0.682` |

> **关键判读**：
> - 全部 4 条 Prompt 的 `pos=1` 在 48 层后结果一致：`Ref_BlockFP8 / C_HyperGEMM / B_Triton_UE8M0_OFF` 均紧密贴合 `Ref_HighPrec`（Top-1 一致率 `4/4`），而 `B_Triton_UE8M0_ON` 与 `A_DeepGEMM_UE8M0_ON` 出现严重偏离（Top-1 跌至 `2/4`，KL 增大至 `0.16–4.25`）。
> - **案例 2** 在 `Ref_HighPrec` 中本就处于 `5486` 与 `7868` 的近打平位置，固定路由下各后端仅偏离 `0.02–0.26` nat，而自然路由下 48 层路由差异使 `A_DG` 跌至 `-2.3314`（云端 `B` 跌至 `-2.8120`）。
> - **案例 3** 在固定非 MoE 的本地 48 层流式中所有后端均在 `-0.22 ~ -0.48`（Top-1 全部一致），说明云端 Group A 的 `-1.3737` 还包含云端非 MoE FP8 Attention/线性层或在线调度路径差异。

### 2. A / B 两套续写汇总对照（各 576 评分位置，前缀有重复）

#### (a) 四条核心 GPU 路径自然路由 KL 与 Top-1 摘要（vs `Ref_HighPrec`）

| 实现 | A 组平均 KL (`n=576`) | B 组平均 KL (`n=576`) | A 组 Top-1 一致率 | B 组 Top-1 一致率 |
|---|---:|---:|---:|---:|
| **`HyperGEMM fp32_det`** | **`0.003397`** | `0.004392` | **`97.92%`** | **`97.40%`** |
| **`Triton E8M0 关闭`** | `0.003680` | **`0.004048`** | `97.74%` | `97.05%` |
| `Triton E8M0 开启` | `0.014703` | `0.014744` | `95.49%` | `95.66%` |
| `DeepGEMM E8M0 开启` | `0.019050` | `0.021896` | `96.53%` | `96.53%` |

> **审慎口径**：在两套续写上，`HyperGEMM fp32_det` 的 KL 均明显低于两个开启 E8M0 的后端；与关闭 E8M0 的 Triton 相比，**两者各有一组 KL 领先**（A 组 `HyperGEMM` 更低，B 组 `Triton E8M0=OFF` 更低）；A 组的 Top-1 差异仅相当于 **1 个位置（`564/576` vs `563/576`）**。四条提示词（576 评分位、且 A/B 共享提示词前缀）的样本量**不足以声称整体模型质量提升**，且**不应把 KL 之比表述为准确率提升倍数**。

#### (b) 相对 `Ref_HighPrec` 的完整指标（`A_all576` 与 `B_all576` 拆解）

| 后端 | 模式 | `A_all576` `\|Δlp\|` `mean / p95 / max` (`>0.5`) | `A_all576` KL / Top-1 | `B_all576` `\|Δlp\|` `mean / p95 / max` | `B_all576` KL / Top-1 |
|---|---|---|---:|---|---:|
| `Ref_BlockFP8` | Fixed 48L | `0.01520 / 0.06553 / 0.19438` (0) | `0.001036` / `99.13%` | `0.01570 / 0.07159 / 0.30567` | `0.001084` / `98.26%` |
| **`C_HyperGEMM_fp32_det`** | Fixed 48L | `0.01518 / 0.07386 / 0.23113` (0) | `0.001023` / `98.61%` | `0.01652 / 0.08285 / 0.29678` | `0.001109` / `98.78%` |
| `C_HyperGEMM_bf16_atomic` | Fixed 48L | `0.01587 / 0.08122 / 0.19808` (0) | `0.000830` / `98.96%` | `0.01587 / 0.07855 / 0.29523` | `0.001022` / `98.44%` |
| `B_Triton_UE8M0_OFF` | Fixed 48L | `0.01578 / 0.07521 / 0.28132` (0) | `0.000910` / `98.26%` | `0.01585 / 0.07670 / 0.28132` | `0.000955` / `98.26%` |
| `B_Triton_UE8M0_ON` | Fixed 48L | `0.02800 / 0.09720 / 2.31342` (3) | `0.005951` / `97.57%` | `0.02996 / 0.11384 / 2.31342` | `0.005970` / `97.57%` |
| `A_DeepGEMM_UE8M0_ON` | Fixed 48L | `0.03547 / 0.11938 / 4.79751` (3) | `0.009559` / `97.22%` | `0.03697 / 0.12634 / 4.79751` | `0.009601` / `97.22%` |
| `Ref_BlockFP8` | Natural 48L | `0.03096 / 0.13396 / 0.46668` (0) | `0.003778` / `97.22%` | `0.03418 / 0.15394 / 0.78584` | `0.004434` / `97.40%` |
| **`C_HyperGEMM_fp32_det`** | Natural 48L | `0.03186 / 0.14893 / 0.46801` (0) | `0.003397` / `97.92%` | `0.03493 / 0.16151 / 0.52045` | `0.004392` / `97.40%` |
| `C_HyperGEMM_bf16_atomic` | Natural 48L | `0.03067 / 0.14376 / 1.10330` (1) | `0.004020` / `97.74%` | `0.04254 / 0.19450 / 1.21456` | `0.007490` / `97.22%` |
| `B_Triton_UE8M0_OFF` | Natural 48L | `0.02904 / 0.13899 / 0.39888` (0) | `0.003680` / `97.74%` | `0.03228 / 0.15817 / 0.60145` | `0.004048` / `97.05%` |
| `B_Triton_UE8M0_ON` | Natural 48L | `0.05086 / 0.19440 / 2.73530` (9) | `0.014703` / `95.49%` | `0.05523 / 0.23290 / 2.73530` | `0.014744` / `95.66%` |
| `A_DeepGEMM_UE8M0_ON` | Natural 48L | `0.06257 / 0.21998 / 6.13800` (9) | `0.019050` / `96.53%` | `0.07042 / 0.32302 / 6.13800` | `0.021896` / `96.53%` |

- **剔除 `pos=1`（`A_no_pos1`, `n = 572`，Natural 48L vs `Ref_HighPrec`）**：`C_HyperGEMM_fp32_det`（`mean=0.03089, p95=0.13916, max=0.46801, 0 处 >0.5, KL=0.00326, top1=97.90%`）与 `Ref_BlockFP8`（`mean=0.02999, KL=0.00367`）及 `B_Triton_UE8M0_OFF`（`mean=0.02875, KL=0.00368`）保持接近；而 `B_ON / A_DG` 即使不含 `pos=1` 仍为 `mean=0.04038 / 0.04640`、`6 处 >0.5`、`KL=0.00900 / 0.00912`。
- **`bf16_atomic` 观察**：在 `B_all576` 自然路由下，`C_HyperGEMM_bf16_atomic` 的 `max=1.21456`、`KL=0.00749` 弱于 `fp32_det`（`max=0.52045`、`KL=0.00439`），继续保留 `fp32_det` 为默认路径、`bf16_atomic` 仅作可选配置。

#### (c) 同语义两两对照 vs 跨 UE8M0 语义对照（`A_all576`, `n = 576`，附 `B_all576` 关键项）

| 对照对 | Fixed-Routing 48L (`mean / p95 / max / KL / top1`) | Natural-Routing 48L (`mean / p95 / max / KL / top1`) |
|---|---|---|
| **`C_det` vs `Ref_BlockFP8`**（同 FP32 语义，`A_all576`） | `0.01639 / 0.08148 / 0.21876 / 0.00135 / 98.61%` | `0.03340 / 0.15546 / 0.53946 / 0.00412 / 96.88%` |
| **`C_det` vs `Ref_BlockFP8`**（同 FP32 语义，`B_all576`） | `0.01944 / 0.09501 / 0.39840 / 0.00172 / 97.92%` | `0.03627 / 0.16898 / 0.56026 / 0.00515 / 97.22%` |
| **`C_det` vs `B_Triton_UE8M0_OFF`**（同 FP32 语义，`A_all576`） | `0.02020 / 0.09313 / 0.36145 / 0.00145 / 98.09%` | `0.03315 / 0.15511 / 0.76289 / 0.00423 / 97.22%` |
| `C_bf16` vs `C_det`（同内核仅归约精度不同，`A_all576`） | `0.01881 / 0.09047 / 0.29755 / 0.00134 / 98.61%` | `0.03301 / 0.15514 / 0.67656 / 0.00422 / 97.92%` |
| `B_Triton_UE8M0_ON` vs `B_Triton_UE8M0_OFF`（仅开关 E8M0，`A_all576`） | `0.03246 / 0.12789 / 2.32293 / 0.00654 / 97.05%` | `0.05671 / 0.22957 / 2.60627 / 0.01532 / 95.31%` |
| `C_det` vs `B_Triton_UE8M0_ON`（跨语义，模拟 M7 C vs B，`A_all576`） | `0.03334 / 0.13310 / 2.54455 / 0.01062 / 98.26%` | `0.05668 / 0.23220 / 3.02675 / 0.02127 / 96.35%` |
| `C_det` vs `A_DeepGEMM_UE8M0_ON`（跨语义，模拟 M7 C vs A，`A_all576`） | `0.03953 / 0.14110 / 5.02864 / 0.01521 / 97.05%` | **`0.06674 / 0.24974 / 6.42945 / 0.02644 / 95.66%`** |

> **关键判读（按 M7 实际门槛 `mean <= 0.05, p95 <= 0.15, max <= 0.50` 核对）**：
> 1. 依据 [`benchmarks/e2e_vllm_verify.py`](benchmarks/e2e_vllm_verify.py)（第 184–186、1061–1063 行）及云端 M7 验收记录，实际 Teacher-Forcing 数值线为 **`mean <= 0.05, p95 <= 0.15, max <= 0.50`**。在该数值线下，`Ref_BlockFP8 vs Ref_HighPrec` 在 `A_all576` 的自然路由结果（`0.03096 / 0.13396 / 0.46668`）满足这三项线（因此不能据此论证理想量化必然超线），而在 `B_all576`（`0.03418 / 0.15394 / 0.78584`）的 `p95` 和 `max` 超线。
> 2. 将三条线用作诊断参考：固定路由 48 层下，`C_det vs Ref_BlockFP8` 在 `A_all576`（`0.01639 / 0.08148 / 0.21876`）与 `B_all576`（`0.01944 / 0.09501 / 0.39840`）**均满足** `0.05 / 0.15 / 0.50`；开启自然路由后，`C_det vs Ref_BlockFP8` 在 `A_all576`（`0.03340 / 0.15546 / 0.53946`）与 `B_all576`（`0.03627 / 0.16898 / 0.56026`）的后两项均超出，且 `C_det vs Ref_HighPrec` 在 `B_all576`（`p95=0.16151, max=0.52045`）也超出。这支持 48 层稀疏路由对差异的放大作用；同时需注意**固定路由不仅固定了专家集合，也固定了路由权重**，故不能把固定与自然路由之间的全部增量都归因于专家集合翻转。
> 3. **我们不修改、不放松任何 M7 原始验收门槛**，所有 M7 原始 Greedy 与 Teacher-Forcing 失败记录继续完整保留。

---

## 五、本地流式重建与云端真实 vLLM 执行的严格区分

| 维度 | 本地 48 层流式重建（M8.2） | 云端真实 vLLM 端到端执行（M7） |
|---|---|---|
| MoE 权重与算子 | 真实 checkpoint 全 48 层 + 真实 vLLM `HyperGemmFusedMoEExperts` / `TritonExperts` / `DeepGemmExperts` | 同左（完整常驻 96 GB 显存） |
| 非 MoE 路径 | 统一可控：FP32 反量化 `q/k/v/o_proj` + FP32 因果 GQA Attention + FP32 `lm_head` | 真实 vLLM FP8 动态量化 `q/k/v/o_proj`（A/B 含 UE8M0）+ FlashAttention/PagedAttention + CUDA Graph + 连续批调度 |
| 同后端本地 vs 云端差异（Natural 48L） | `local_C_det` vs `cloud_C_onA`：`mean=0.05073, p95=0.22997, max=0.8452`<br>`local_B_ON` vs `cloud_B`：`mean=0.0609, p95=0.2880, max=1.8678`<br>`local_A_DG` vs `cloud_A`：`mean=0.0576, p95=0.2703, max=1.5855` | 反映非 MoE FP8 Attention 线性层与 PagedAttention/调度器引起的额外路径分歧 |
| 结论边界 | 可隔离验证全 48 层 MoE 算子自身（含全 48 层原 `tests/ref.py` 契约）及 `UE8M0 vs FP32` 量化语义直至 `lm_head` 的数值关系，**本地复现了云端 `C vs A` 的偏差趋势**（本地 `0.06674 / 0.24974 / 6.42945` vs 云端 `0.0697 / 0.26799 / 6.4126`） | **不可被本地流式直接替代**：若需在线端到端验证完整 vLLM 服务栈在关闭 `VLLM_USE_DEEP_GEMM_E8M0=0` 后与 HyperGEMM 的一致性，仍需在大显存 SM120 卡上执行一次真实的 `vLLM (Triton + E8M0=0)` 对照（已备好 [`scripts/m8_1_rca/cloud_capture_minimal_tensors.py`](scripts/m8_1_rca/cloud_capture_minimal_tensors.py)，当前不租卡） |

---

## 六、总结（已证实 / 未复现问题 / 剩余边界）

- **已证实**：
  1. **原设计契约 48/48 全层通过**：在真实 `Qwen3-30B-A3B-FP8` 全 48 层（`48 × 1,160` tokens、`384` 条单序列）上，相对未修改的原始 `tests/ref.py::ref_fused_moe_fp32`，`C_HyperGEMM_fp32_det` **48/48 层 & 384/384 序列均通过 `rel_l2 <= 0.005` 且 `cos >= 0.9999`**（最大层误差 `L33 = 0.002332`，最小 `cos = 0.99999728`），设备端动态量化与 `tests/ref.py::quant_fp8_1x128` 48/48 层逐比特一致，且同进程 `HyperGemmFusedMoEExperts` 适配层与直接调用在 `L0/L4/L29` 上逐比特一致。
  2. **M8 `Ref_BlockFP8` 越线原因已定位**：M8 归档单层统计中 42/48 层超出 `0.005` 源自 `task4_branch_and_perm.py` 使用 Python 标量 `448.0 / denom` 与 `tests/ref.py` 张量常量除法间的 1-ULP `reference_drift`（均值 `0.007070`，每层翻转约 `1,861` 个 E4M3 中点）。
  3. **全 48 层 `UE8M0 vs FP32` 对照**：在 A/B 两套续写上，`HyperGEMM fp32_det` 相对 `Ref_HighPrec` 的平均 KL（`0.003397 / 0.004392`）均明显低于 `Triton UE8M0=ON`（`0.014703 / 0.014744`）与 `DeepGEMM UE8M0=ON`（`0.019050 / 0.021896`），与 `Triton UE8M0=OFF`（`0.003680 / 0.004048`）互有胜负；全部 4 条 Prompt 的 `pos=1` 巨幅偏离主要源自 SM120 默认 `UE8M0`（`ceil`）在前层高估首 token 巨型激活，且与 L46–L47 回落阶段的相消放大机制一致。
  4. **第 5 项四点全部核实**：UE8M0 实为 `ceil`（vLLM docstring 有误）；`336.28 → 320.00` 确含 BF16 中间舍入偶舍入中点效应；UE8M0 为可变 `[1.0, 2.0)` 步长放大而非固定 1 bit 尾数损失；关闭 `E8M0=0` 同时触发 Triton 融合 FP32 SwiGLU 算子切换，以及 `TritonOrDeepGemmExperts` 在 `T=14` 回退 Triton、`T=144` 报错（具体切换边界未做全宽度扫描）。
- **本地验证范围内未发现的问题**：全 48 层 `0` 非有限值、`0` 单层原契约失败；未发现 HyperGEMM CUDA Kernel 或 vLLM 适配层正确性缺陷，保持 `csrc/`、`python/`、`benchmarks/`、`tests/ref.py` 冻结。
- **剩余边界（当前不租卡）**：
  1. 本地 48 层流式重建不等同于云端真实 vLLM 服务栈（含 FP8 Attention Linear、PagedAttention、连续批与 CUDA Graph），云端 M7 严格 Greedy/TF 失败记录完整保留；
  2. 尚未在云端大显存卡上执行 `vLLM (Triton + VLLM_USE_DEEP_GEMM_E8M0=0)` 与 `HyperGEMM` 的在线端到端一致性复测；
  3. 样本量（4 条提示词、每组 576 评分位）不足以宣称整体模型质量提升，也不支持将本地精度结果与云端不同机器上的吞吐计时合并为单一端到端声称。
