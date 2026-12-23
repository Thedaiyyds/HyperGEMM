"""M8.2 regression tests separating optional vLLM/snapshot GPU tests from offline archive checks.

Default collection requires ONLY `pytest` and `torch` (no top-level `vllm` or `safetensors` imports).
  - `@pytest.mark.vllm`: operator probes requiring optional `vllm` + SM12x GPU.
  - `@pytest.mark.snapshot`: real Layer-0 reference cross-check requiring `safetensors` +
    `HYPERGEMM_QWEN3_SNAPSHOT_DIR` pointing to the pinned `Qwen/Qwen3-30B-A3B-FP8` snapshot.
  - `@pytest.mark.archive`: offline schema/value verification of archived M8.2 JSONs (CPU-safe,
    does NOT run the model or substitute for GPU kernel tests).
"""
from __future__ import annotations

import json
import math
import os
import sys

import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAPSHOT_DIR = os.environ.get("HYPERGEMM_QWEN3_SNAPSHOT_DIR", "")
AUDIT_JSON = os.path.join(
    REPO_ROOT,
    "docs",
    "experiments",
    "m8_2_validation",
    "req5_ue8m0_and_paths_audit.json",
)


def _require_sm12x_cuda() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("Requires SM12x Blackwell GPU")


@pytest.mark.vllm
def test_ue8m0_rounding_direction_is_ceil_pow2() -> None:
    """Verify vLLM C++ per_token_group_fp8_quant with use_ue8m0=True rounds scales UP (ceil)."""
    _require_sm12x_cuda()
    fp8_utils = pytest.importorskip("vllm.model_executor.layers.quantization.utils.fp8_utils")

    dev = torch.device("cuda:0")
    vals = [448.0 * 0.5, 448.0 * 0.501, 336.28, 448.0 * 0.999, 448.0, 448.0 * 1.001]
    x = torch.zeros((len(vals), 128), device=dev, dtype=torch.float32)
    for i, v in enumerate(vals):
        x[i, 0] = v
    _, s_u8 = fp8_utils.per_token_group_quant_fp8(x, 128, use_ue8m0=True)
    for i, v in enumerate(vals):
        expected = 2.0 ** math.ceil(math.log2(v / 448.0))
        assert float(s_u8[i, 0]) == expected, f"val={v}: got {float(s_u8[i, 0])}, expected ceil {expected}"


@pytest.mark.vllm
def test_336_28_bf16_midpoint_vs_fp32_ue8m0_divergence() -> None:
    """Verify 336.28 -> 320.00 requires intermediate BF16 rounding (336.28 -> 336.0 tie -> 320.0),
    whereas direct FP32 336.28 with UE8M0 scale=1.0 rounds UP to 352.00."""
    _require_sm12x_cuda()
    fp8_utils = pytest.importorskip("vllm.model_executor.layers.quantization.utils.fp8_utils")

    dev = torch.device("cuda:0")
    x_f32 = torch.zeros((1, 128), device=dev, dtype=torch.float32)
    x_f32[0, 0] = 336.28
    x_bf16 = x_f32.to(torch.bfloat16)
    assert float(x_bf16[0, 0]) == 336.0

    q_f32, s_f32 = fp8_utils.per_token_group_quant_fp8(x_f32, 128, use_ue8m0=True)
    q_bf16, s_bf16 = fp8_utils.per_token_group_quant_fp8(x_bf16, 128, use_ue8m0=True)
    assert float(s_f32[0, 0]) == 1.0 and float(s_bf16[0, 0]) == 1.0
    assert float(q_f32[0, 0].to(torch.float32)) == 352.0
    assert float(q_bf16[0, 0].to(torch.float32)) == 320.0


@pytest.mark.vllm
def test_triton_e8m0_off_fused_swiglu_no_bf16_roundtrip() -> None:
    """Verify ops.silu_and_mul_per_block_quant (Triton E8M0=0 path) preserves FP32 SwiGLU without BF16 round-trip."""
    _require_sm12x_cuda()
    ops = pytest.importorskip("vllm._custom_ops")

    dev = torch.device("cuda:0")
    inp = torch.zeros((1, 256), device=dev, dtype=torch.bfloat16)
    inp[0, 0] = 10.0
    inp[0, 128] = 33.5
    q, s = ops.silu_and_mul_per_block_quant(inp, group_size=128, quant_dtype=torch.float8_e4m3fn)
    exact = (10.0 / (1.0 + math.exp(-10.0))) * 33.5  # 334.9848 (BF16 would round to 336.0)
    deq = float(q[0, 0].to(torch.float32)) * float(s[0, 0])
    assert abs(deq - exact) < 1e-3, f"expected ~{exact:.4f}, got {deq:.4f}"


@pytest.mark.snapshot
def test_vectorized_fp64_ref_matches_scalar_ref_layer0() -> None:
    """Verify expert-grouped vectorized FP64 reference matches scalar reference to <1e-12 on real Layer 0."""
    _require_sm12x_cuda()
    safetensors = pytest.importorskip("safetensors")
    if not SNAPSHOT_DIR or not os.path.exists(os.path.join(SNAPSHOT_DIR, "model-00001-of-00007.safetensors")):
        pytest.skip("Set HYPERGEMM_QWEN3_SNAPSHOT_DIR to pinned Qwen3-30B-A3B-FP8 snapshot")

    m8_1_dir = os.path.join(REPO_ROOT, "scripts", "m8_1_rca")
    m8_2_dir = os.path.join(REPO_ROOT, "scripts", "m8_2_validation")
    for d in (m8_1_dir, m8_2_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    from task2_3_real_layer0_3path import load_raw_layer_experts, reconstruct_layer_pre_moe
    from task4_branch_and_perm import fp64_moe_ref_selected_rows
    from run_full_48layer_validation import ShardedSafetensorsReader, fp64_moe_ref_vectorized

    dev = torch.device("cuda:0")
    cfg = json.load(open(os.path.join(SNAPSHOT_DIR, "config.json")))
    reader = ShardedSafetensorsReader(SNAPSHOT_DIR)
    try:
        tids = [840, 20772, 279, 15134, 1344, 1614, 369, 264, 4800, 14828, 304, 220, 18, 12456]
        h0 = reader.get_tensor("model.embed_tokens.weight")[torch.tensor(tids, dtype=torch.long)].to(dev, torch.bfloat16)
        with safetensors.safe_open(os.path.join(SNAPSHOT_DIR, "model-00001-of-00007.safetensors"), framework="pt", device="cpu") as sf:
            pre = reconstruct_layer_pre_moe(sf, 0, h0, cfg, dev)
            w1, w2, w1s, w2s, _ = load_raw_layer_experts(sf, 0, 128, dev)
        r_sc = fp64_moe_ref_selected_rows(pre["x_moe_in"], w1, w2, w1s, w2s, pre["topk_ids"], pre["topk_weights"], list(range(len(tids))))
        r_vc = fp64_moe_ref_vectorized(pre["x_moe_in"], w1, w2, w1s, w2s, pre["topk_ids"], pre["topk_weights"], mode="both")
        assert float((r_sc["out_unquant_fp64"] - r_vc["out_highprec_fp64"]).abs().max()) < 1e-12
        assert torch.equal(r_sc["out_unquant_fp64"].to(torch.bfloat16), r_vc["out_highprec_bf16"])
        q_diff = (r_sc["out_quant_bf16"].float() - r_vc["out_blockfp8_bf16"].float()).abs()
        assert float(q_diff.max()) < 1e-5
        assert int((q_diff > 0).sum()) <= 4  # at most rare 1-BF16-ULP FP32 expert-sum order ties
    finally:
        reader.close()


@pytest.mark.archive
def test_req5_audit_json_records_sm120_e8m0_off_deepgemm_behavior() -> None:
    """Offline archive check: verify saved Requirement 5 audit records T=14 fallback and T=144 RuntimeError under E8M0=0."""
    assert os.path.exists(AUDIT_JSON)
    d = json.load(open(AUDIT_JSON))
    e0 = d["e8m0_toggle_backend_dispatch"]["VLLM_USE_DEEP_GEMM_E8M0=0"]["backends"]["auto"]["T_probes"]
    assert e0["14"]["selected_experts_impl"] == "TritonExperts" and e0["14"]["status"] == "OK"
    assert e0["144"]["selected_experts_impl"] == "DeepGemmExperts" and e0["144"]["status"] == "ERROR"
    assert "Unsupported architecture or scaling factor types" in e0["144"]["error"]


@pytest.mark.archive
def test_full48_validation_artifacts_integrity() -> None:
    """Offline archive check: verify archived 48-layer streaming JSONs cover 48 layers with 0 non-finite outputs
    and record lower mean KL vs Ref_HighPrec for HyperGEMM than UE8M0-enabled backends."""
    val_dir = os.path.dirname(AUDIT_JSON)
    p_on = os.path.join(val_dir, "full48_layers_e8m0_on.json")
    p_off = os.path.join(val_dir, "full48_layers_e8m0_off.json")
    p_lg = os.path.join(val_dir, "full48_logits_and_parity.json")
    assert os.path.exists(p_on) and os.path.exists(p_off) and os.path.exists(p_lg)

    d_on = json.load(open(p_on))
    d_off = json.load(open(p_off))
    d_lg = json.load(open(p_lg))

    assert len(d_on["layers"]) == 48 and len(d_off["layers"]) == 48
    for lrep in d_on["layers"]:
        for b in ["C_HyperGEMM_fp32_det", "C_HyperGEMM_bf16_atomic", "B_Triton_UE8M0_ON", "A_DeepGEMM_UE8M0_ON"]:
            assert lrep["same_input_per_layer"][b]["vs_Ref_BlockFP8_all"]["nonfinite"] == 0
    for lrep in d_off["layers"]:
        assert lrep["same_input_per_layer"]["B_Triton_UE8M0_OFF"]["vs_Ref_BlockFP8_all"]["nonfinite"] == 0

    # Verify natural 48L A_all576: mean KL vs Ref_HighPrec (archive-level check, not kernel 0.005 rel_l2 contract)
    nat = d_lg["modes"]["natural_routing_48L"]["aggregate_pairwise"]
    kl_c = nat["C_HyperGEMM_fp32_det__vs__Ref_HighPrec"]["A_all576"]["kl_ref_to_cand"]["mean"]
    kl_bon = nat["B_Triton_UE8M0_ON__vs__Ref_HighPrec"]["A_all576"]["kl_ref_to_cand"]["mean"]
    kl_adg = nat["A_DeepGEMM_UE8M0_ON__vs__Ref_HighPrec"]["A_all576"]["kl_ref_to_cand"]["mean"]
    assert kl_c < 0.005 and kl_bon > 3.0 * kl_c and kl_adg > 4.0 * kl_c

    # Verify Case 1 pos=1: all FP32-scale paths match Ref_HighPrec top-1 while UE8M0 paths diverge >2 nats
    c1 = d_lg["modes"]["natural_routing_48L"]["pinned_positions"]["case1_A_seq0_pos1"]["local_48L_backends"]
    ref_top1 = c1["Ref_HighPrec"]["top1_id"]
    for b in ["Ref_BlockFP8", "C_HyperGEMM_fp32_det", "B_Triton_UE8M0_OFF"]:
        assert c1[b]["top1_id"] == ref_top1
    assert abs(c1["B_Triton_UE8M0_ON"]["target_logprob"] - c1["Ref_HighPrec"]["target_logprob"]) > 2.0
    assert abs(c1["A_DeepGEMM_UE8M0_ON"]["target_logprob"] - c1["Ref_HighPrec"]["target_logprob"]) > 5.0
