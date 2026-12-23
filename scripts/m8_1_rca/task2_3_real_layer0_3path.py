#!/usr/bin/env python3
"""M8.1 Tasks 2, 3, and 5a: Real Qwen3-30B-A3B-FP8 Layer-0 reconstruction, 3-path audit,
and stage-by-stage numerical comparison on local RTX 5060 Ti.

Paths compared on IDENTICAL Layer-0 real checkpoint weights + reconstructed activations
+ fixed (topk_ids, topk_weights):
  Path 1a: Independent FP64 exact block-FP8 reference decoded directly from safetensors
           (1x128 FP32-scale input quant, 128x128 weight scaling, FP64 blockwise dot,
            FP32 SwiGLU, 1x128 re-quant, FC2 FP64 blockwise dot, FP32 weighted reduce).
  Path 1b: Unquantized-activation FP64 reference (exact dequantized FP8 weights, no act quant).
  Path 2 : Direct hypergemm.fused_moe_fp8 (fp32_det, bf16_atomic, and do_finalize=False).
  Path 3 : Real vLLM 0.35.0 FusedMoEFactory + Fp8Config + RoutedExperts.weight_loader:
           - 3-C: HyperGemmFusedMoEExperts (fp32_det & bf16_atomic)
           - 3-B: TritonExperts (default SM120 UE8M0 act quant)
           - 3-A: Native auto TritonOrDeepGemmExperts (DeepGemmExperts UE8M0)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

import hypergemm

# Reuse independent FP64 reference & metrics from task4 script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from task4_branch_and_perm import (
    fp64_moe_ref_selected_rows,
    fp8_e4m3_quant_1x128_fp64_ref,
    row_metrics,
)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    return (y * weight.to(torch.float32)).to(x.dtype)


def dequant_block_fp8(w_fp8: torch.Tensor, scale_inv: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    N, K = w_fp8.shape
    nb, kb = N // block_size, K // block_size
    assert scale_inv.shape == (nb, kb), f"Unexpected scale shape {scale_inv.shape} for weight {w_fp8.shape}"
    w_f = w_fp8.to(torch.float32).reshape(nb, block_size, kb, block_size)
    s_f = scale_inv.to(torch.float32)[:, None, :, None]
    return (w_f * s_f).reshape(N, K)


def apply_rope(x: torch.Tensor, positions: torch.Tensor, rope_theta: float = 1000000.0) -> torch.Tensor:
    # x: [T, num_heads, head_dim]
    T, Hn, D = x.shape
    half = D // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float64) / D))
    angles = positions.to(torch.float64)[:, None] * inv_freq[None, :]  # [T, half]
    cos = torch.cos(angles).to(torch.float32)[:, None, :]
    sin = torch.sin(angles).to(torch.float32)[:, None, :]
    xf = x.to(torch.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(x.dtype)


def reconstruct_layer_pre_moe(
    sf: Any,
    layer_idx: int,
    h_in: torch.Tensor,  # [T, H] bf16
    cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Run exact Qwen3MoeDecoderLayer self-attention + norms + router gate in BF16/FP32."""
    p = f"model.layers.{layer_idx}"
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1000000.0))
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    top_k = int(cfg["num_experts_per_tok"])
    norm_topk = bool(cfg.get("norm_topk_prob", True))

    T, H = h_in.shape
    in_norm_w = sf.get_tensor(f"{p}.input_layernorm.weight").to(device)
    x_norm = rms_norm(h_in, in_norm_w, eps)

    def fp8_lin(name: str, x: torch.Tensor) -> torch.Tensor:
        w = sf.get_tensor(f"{p}.self_attn.{name}.weight").to(device)
        s = sf.get_tensor(f"{p}.self_attn.{name}.weight_scale_inv").to(device)
        w_deq = dequant_block_fp8(w, s).to(torch.float32)
        return F.linear(x.to(torch.float32), w_deq).to(torch.bfloat16)

    q = fp8_lin("q_proj", x_norm).view(T, n_q, head_dim)
    k = fp8_lin("k_proj", x_norm).view(T, n_kv, head_dim)
    v = fp8_lin("v_proj", x_norm).view(T, n_kv, head_dim)

    # Qwen3 per-head QK-RMSNorm
    q_norm_w = sf.get_tensor(f"{p}.self_attn.q_norm.weight").to(device)
    k_norm_w = sf.get_tensor(f"{p}.self_attn.k_norm.weight").to(device)
    q = rms_norm(q, q_norm_w, eps)
    k = rms_norm(k, k_norm_w, eps)

    pos = torch.arange(T, device=device)
    q = apply_rope(q, pos, rope_theta)
    k = apply_rope(k, pos, rope_theta)

    # Causal GQA attention in FP32 for exact reference stability
    groups = n_q // n_kv
    k_rep = k.repeat_interleave(groups, dim=1)  # [T, n_q, head_dim]
    v_rep = v.repeat_interleave(groups, dim=1)
    qf = q.permute(1, 0, 2).to(torch.float32)      # [n_q, T, D]
    kf = k_rep.permute(1, 0, 2).to(torch.float32)
    vf = v_rep.permute(1, 0, 2).to(torch.float32)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(head_dim)
    causal = torch.triu(torch.ones((T, T), device=device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal.unsqueeze(0), float("-inf"))
    attn_probs = torch.softmax(scores, dim=-1)
    attn_out = torch.matmul(attn_probs, vf).permute(1, 0, 2).contiguous().view(T, n_q * head_dim).to(torch.bfloat16)

    o_out = fp8_lin("o_proj", attn_out)
    residual_post_attn = (h_in.to(torch.float32) + o_out.to(torch.float32)).to(torch.bfloat16)

    post_norm_w = sf.get_tensor(f"{p}.post_attention_layernorm.weight").to(device)
    x_moe_in = rms_norm(residual_post_attn, post_norm_w, eps)

    gate_w = sf.get_tensor(f"{p}.mlp.gate.weight").to(device)  # [128, 2048] bf16
    router_logits = F.linear(x_moe_in.to(torch.float32), gate_w.to(torch.float32))
    probs = torch.softmax(router_logits, dim=-1)
    top9_vals, top9_idx = torch.topk(router_logits, k=top_k + 1, dim=-1)
    topk_probs, topk_ids = torch.topk(probs, k=top_k, dim=-1)
    if norm_topk:
        topk_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
    else:
        topk_weights = topk_probs

    return {
        "residual_post_attn": residual_post_attn,
        "x_moe_in": x_moe_in,
        "gate_w": gate_w,
        "router_logits_fp32": router_logits,
        "topk_ids": topk_ids.to(torch.int32),
        "topk_weights": topk_weights.to(torch.float32),
        "margin_8_vs_9_logit": (top9_vals[:, top_k - 1] - top9_vals[:, top_k]).tolist(),
        "top9_logits": top9_vals.tolist(),
        "top9_ids": top9_idx.tolist(),
    }


def load_raw_layer_experts(
    sf: Any, layer_idx: int, E: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Independently decode raw checkpoint gate/up/down weights & FP32 scales from safetensors."""
    p = f"model.layers.{layer_idx}.mlp.experts"
    w1_list, w1s_list, w2_list, w2s_list = [], [], [], []
    raw_shapes = {}
    for e in range(E):
        gw = sf.get_tensor(f"{p}.{e}.gate_proj.weight")
        gs = sf.get_tensor(f"{p}.{e}.gate_proj.weight_scale_inv")
        uw = sf.get_tensor(f"{p}.{e}.up_proj.weight")
        us = sf.get_tensor(f"{p}.{e}.up_proj.weight_scale_inv")
        dw = sf.get_tensor(f"{p}.{e}.down_proj.weight")
        ds = sf.get_tensor(f"{p}.{e}.down_proj.weight_scale_inv")
        if e == 0:
            raw_shapes = {
                "gate_w": (list(gw.shape), str(gw.dtype)),
                "gate_s": (list(gs.shape), str(gs.dtype)),
                "up_w": (list(uw.shape), str(uw.dtype)),
                "up_s": (list(us.shape), str(us.dtype)),
                "down_w": (list(dw.shape), str(dw.dtype)),
                "down_s": (list(ds.shape), str(ds.dtype)),
            }
        # Pack [gate, up] along dim 0 (matches vLLM w1=gate, w3=up -> w13)
        w1_list.append(torch.cat([gw, uw], dim=0))
        w1s_list.append(torch.cat([gs, us], dim=0))
        w2_list.append(dw)
        w2s_list.append(ds)
    w1 = torch.stack(w1_list, dim=0).to(device).contiguous()
    w1_s = torch.stack(w1s_list, dim=0).to(device=device, dtype=torch.float32).contiguous()
    w2 = torch.stack(w2_list, dim=0).to(device).contiguous()
    w2_s = torch.stack(w2s_list, dim=0).to(device=device, dtype=torch.float32).contiguous()
    return w1, w2, w1_s, w2_s, raw_shapes


def _ensure_vllm_dist_init() -> None:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.v1.worker.workspace import init_workspace_manager

    if not torch.distributed.is_initialized():
        init_workspace_manager(torch.device("cuda"))
        port = 29500 + (os.getpid() % 1000)
        with set_current_vllm_config(VllmConfig()):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"tcp://127.0.0.1:{port}",
                local_rank=0,
                backend="nccl",
            )
            initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)


def build_and_load_real_vllm_layer(
    sf: Any,
    layer_idx: int,
    moe_backend: str,
    cfg: Dict[str, Any],
    device: torch.device,
    *,
    reduction_mode: str | None = None,
    deterministic: bool | None = None,
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """Build real vLLM 0.35.0 FusedMoEFactory and load weights via RoutedExperts.weight_loader."""
    _ensure_vllm_dist_init()
    from vllm.config import KernelConfig, ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    if reduction_mode is not None:
        os.environ["HYPERGEMM_VLLM_REDUCTION_MODE"] = reduction_mode
    if deterministic is not None:
        os.environ["HYPERGEMM_VLLM_DETERMINISTIC"] = "1" if deterministic else "0"

    E = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    H = int(cfg["hidden_size"])
    I = int(cfg["moe_intermediate_size"])
    norm_topk = bool(cfg.get("norm_topk_prob", True))

    kc = KernelConfig() if moe_backend == "auto" else KernelConfig(moe_backend=moe_backend)
    vllm_cfg = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=1), kernel_config=kc)
    qcfg = Fp8Config(is_checkpoint_fp8_serialized=True, activation_scheme="dynamic", weight_block_size=[128, 128])

    p = f"model.layers.{layer_idx}.mlp"
    with set_current_vllm_config(vllm_cfg):
        gate = GateLinear(input_size=H, output_size=E, params_dtype=torch.bfloat16, prefix=f"{p}.gate").to(device)
        with torch.no_grad():
            gate.weight.copy_(sf.get_tensor(f"{p}.gate.weight").to(device))

        moe = FusedMoEFactory(
            shared_experts=None,
            gate=gate,
            num_experts=E,
            top_k=top_k,
            hidden_size=H,
            intermediate_size=I,
            renormalize=norm_topk,
            quant_config=qcfg,
            params_dtype=torch.bfloat16,
            prefix=f"{p}.experts",
        ).to(device)

        re_mod = moe.routed_experts if hasattr(moe, "routed_experts") else moe
        # Load EVERY expert weight & weight_scale_inv through vLLM's REAL weight_loader!
        w13_param = re_mod.w13_weight
        w2_param = re_mod.w2_weight
        w13s_param = re_mod.w13_weight_scale_inv
        w2s_param = re_mod.w2_weight_scale_inv
        for e in range(E):
            w13_param.weight_loader(w13_param, sf.get_tensor(f"{p}.experts.{e}.gate_proj.weight"), f"{p}.experts.{e}.gate_proj.weight", "w1", e)
            w13_param.weight_loader(w13_param, sf.get_tensor(f"{p}.experts.{e}.up_proj.weight"), f"{p}.experts.{e}.up_proj.weight", "w3", e)
            w2_param.weight_loader(w2_param, sf.get_tensor(f"{p}.experts.{e}.down_proj.weight"), f"{p}.experts.{e}.down_proj.weight", "w2", e)
            w13s_param.weight_loader(w13s_param, sf.get_tensor(f"{p}.experts.{e}.gate_proj.weight_scale_inv"), f"{p}.experts.{e}.gate_proj.weight_scale_inv", "w1", e)
            w13s_param.weight_loader(w13s_param, sf.get_tensor(f"{p}.experts.{e}.up_proj.weight_scale_inv"), f"{p}.experts.{e}.up_proj.weight_scale_inv", "w3", e)
            w2s_param.weight_loader(w2s_param, sf.get_tensor(f"{p}.experts.{e}.down_proj.weight_scale_inv"), f"{p}.experts.{e}.down_proj.weight_scale_inv", "w2", e)

        # Snapshot pre-process_weights_after_loading for layout audit
        pre_w13 = re_mod.w13_weight.data.clone()
        pre_w2 = re_mod.w2_weight.data.clone()
        pre_w13s = re_mod.w13_weight_scale_inv.data.clone()
        pre_w2s = re_mod.w2_weight_scale_inv.data.clone()

        re_mod.quant_method.process_weights_after_loading(re_mod)

    qm = re_mod.quant_method
    fe = qm.moe_kernel.fused_experts
    info = {
        "requested_backend": moe_backend,
        "actual_fp8_backend": str(qm.fp8_backend),
        "experts_cls": type(fe).__name__,
        "expects_unquantized_inputs": bool(fe.expects_unquantized_inputs),
        "finalize_impl": type(fe.finalize_weight_and_reduce_impl()).__name__,
        "renormalize": bool(moe.renormalize) if hasattr(moe, "renormalize") else None,
        "apply_router_weight_on_input": bool(re_mod.apply_router_weight_on_input),
        "pre_w13_shape": list(pre_w13.shape),
        "pre_w13s_shape": list(pre_w13s.shape),
        "pre_w13s_stride": list(pre_w13s.stride()),
        "post_w13_dtype": str(re_mod.w13_weight.dtype),
        "post_w13s_dtype": str(re_mod.w13_weight_scale_inv.dtype),
        "post_w13s_shape": list(re_mod.w13_weight_scale_inv.shape),
        "post_w13s_stride": list(re_mod.w13_weight_scale_inv.stride()),
        "post_w2s_dtype": str(re_mod.w2_weight_scale_inv.dtype),
        "post_w2s_shape": list(re_mod.w2_weight_scale_inv.shape),
        "post_w2s_stride": list(re_mod.w2_weight_scale_inv.stride()),
        "_pre_tensors": (pre_w13, pre_w2, pre_w13s, pre_w2s),
    }
    return moe, re_mod, vllm_cfg, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot-dir", default=os.environ.get("HYPERGEMM_QWEN3_SNAPSHOT_DIR", ""))
    ap.add_argument("--quality-dir", default=os.environ.get("HYPERGEMM_M7_QUALITY_DIR", ""))
    ap.add_argument("--out-json", default="docs/experiments/m8_1_rca/task2_3_real_layer0_3path.json")
    ap.add_argument("--out-dump", default="docs/experiments/m8_1_rca/layer0_real_inputs.pt")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    cfg = json.load(open(os.path.join(args.snapshot_dir, "config.json")))
    E, top_k, H, I = int(cfg["num_experts"]), int(cfg["num_experts_per_tok"]), int(cfg["hidden_size"]), int(cfg["moe_intermediate_size"])
    shard1 = os.path.join(args.snapshot_dir, "model-00001-of-00007.safetensors")

    gA = json.load(open(os.path.join(args.quality_dir, "greedy_A_native_auto.json")))
    seq0_prompt_ids = list(gA[0]["prompt_token_ids"])  # len 14, pos=0 is 840 ('Ex'), pos=1 is 20772 ('plain')
    all4_pos0_ids = [int(r["prompt_token_ids"][0]) for r in gA]
    print(f"seq0 prompt_token_ids (len={len(seq0_prompt_ids)}): {seq0_prompt_ids}")
    print(f"all 4 prompts pos=0 token_ids: {all4_pos0_ids}")

    with safe_open(shard1, framework="pt", device="cpu") as sf:
        embed_w = sf.get_tensor("model.embed_tokens.weight")  # [151936, 2048] bf16 on CPU
        h0_seq0 = embed_w[torch.tensor(seq0_prompt_ids, dtype=torch.long)].to(device=device, dtype=torch.bfloat16)
        pre0 = reconstruct_layer_pre_moe(sf, 0, h0_seq0, cfg, device)

        x_moe = pre0["x_moe_in"]            # [14, 2048] bf16
        topk_ids = pre0["topk_ids"]         # [14, 8] int32
        topk_weights = pre0["topk_weights"] # [14, 8] fp32

        # Inspect activation magnitude statistics at pos=0..4
        act_stats = []
        for pos in range(len(seq0_prompt_ids)):
            v = x_moe[pos].to(torch.float32)
            blks = v.reshape(H // 128, 128).abs().amax(dim=-1)
            act_stats.append({
                "pos": pos,
                "tid": seq0_prompt_ids[pos],
                "l2_norm": float(torch.linalg.norm(v).item()),
                "absmax": float(v.abs().max().item()),
                "blk_amax_min": float(blks.min().item()),
                "blk_amax_max": float(blks.max().item()),
                "topk_ids": topk_ids[pos].tolist(),
                "topk_weights": [round(x, 6) for x in topk_weights[pos].tolist()],
                "margin_8_vs_9_logit": float(pre0["margin_8_vs_9_logit"][pos]),
            })

        print("\n=== LAYER-0 RECONSTRUCTED MOE INPUT STATS (seq=0 prompt, len=14) ===")
        for s in act_stats[:6]:
            print(f"  pos={s['pos']:2d} tid={s['tid']:6d} | norm={s['l2_norm']:8.3f} absmax={s['absmax']:8.3f} blk_amax=[{s['blk_amax_min']:.3f}, {s['blk_amax_max']:.3f}] | margin_8_9={s['margin_8_vs_9_logit']:.4f} | top8={s['topk_ids']}")

        # Load raw Layer-0 experts independently from safetensors
        w1_raw, w2_raw, w1s_raw, w2s_raw, raw_shapes = load_raw_layer_experts(sf, 0, E, device)
        print("\nRaw safetensors expert 0 shapes/dtypes:", raw_shapes)
        print(f"w1s_raw stats: min={w1s_raw.min().item():.4e} max={w1s_raw.max().item():.4e} finite={bool(torch.isfinite(w1s_raw).all())}")
        print(f"w2s_raw stats: min={w2s_raw.min().item():.4e} max={w2s_raw.max().item():.4e} finite={bool(torch.isfinite(w2s_raw).all())}")

        # Save real Layer-0 weights & reconstructed activations for Task 4 real-weight sweep!
        os.makedirs(os.path.dirname(args.out_dump), exist_ok=True)
        torch.save(
            {
                "w1_fp8": w1_raw.cpu(),
                "w2_fp8": w2_raw.cpu(),
                "w1_scale": w1s_raw.cpu(),
                "w2_scale": w2s_raw.cpu(),
                "x_seq0": x_moe.cpu(),
                "topk_ids_seq0": topk_ids.cpu(),
                "topk_weights_seq0": topk_weights.cpu(),
                "x_pos0": x_moe[0].cpu(),
                "topk_ids_pos0": topk_ids[0].cpu(),
                "topk_weights_pos0": topk_weights[0].cpu(),
                "x_pos2": x_moe[2].cpu(),
                "topk_ids_pos2": topk_ids[2].cpu(),
                "topk_weights_pos2": topk_weights[2].cpu(),
            },
            args.out_dump,
        )

        # ---- PATH 1a & 1b: Independent FP64 exact block-FP8 ref + Unquantized activation ref ----
        all_rows = list(range(len(seq0_prompt_ids)))
        ref = fp64_moe_ref_selected_rows(
            x_moe, w1_raw, w2_raw, w1s_raw, w2s_raw, topk_ids, topk_weights, all_rows, return_stages=True
        )
        y_ref_q = ref["out_quant_bf16"]    # [14, 2048] bf16
        y_ref_u = ref["out_unquant_fp64"]  # [14, 2048] fp64

        # ---- PATH 2: Direct HyperGEMM fp32_det & bf16_atomic + stage-by-stage (do_finalize=False) ----
        y_hg_det = hypergemm.fused_moe_fp8(
            x_moe, w1_raw, w2_raw, w1s_raw, w2s_raw, topk_ids, topk_weights,
            w1_order="gate_up", do_finalize=True, deterministic=True, reduction_mode="fp32_det",
        )
        y_hg_det_rep = hypergemm.fused_moe_fp8(
            x_moe, w1_raw, w2_raw, w1s_raw, w2s_raw, topk_ids, topk_weights,
            w1_order="gate_up", do_finalize=True, deterministic=True, reduction_mode="fp32_det",
        )
        y_hg_bf16 = hypergemm.fused_moe_fp8(
            x_moe, w1_raw, w2_raw, w1s_raw, w2s_raw, topk_ids, topk_weights,
            w1_order="gate_up", do_finalize=True, deterministic=False, reduction_mode="bf16_atomic",
        )
        y_hg_unfin, tok_map, m_off = hypergemm.fused_moe_fp8(
            x_moe, w1_raw, w2_raw, w1s_raw, w2s_raw, topk_ids, topk_weights,
            w1_order="gate_up", do_finalize=False, deterministic=True, reduction_mode="fp32_det",
        )
        torch.cuda.synchronize()

        # Stage-by-stage per-expert FC2 check for pos=0 and pos=2
        tm_list = tok_map.cpu().tolist()
        inv_map = {s: p_idx for p_idx, s in enumerate(tm_list)}
        stage_fc2_audit = {}
        for r_idx in (0, 2):
            per_exp = []
            for exp_info in ref["stages"][r_idx]["experts"]:
                slot = exp_info["slot"]
                p_idx = inv_map[r_idx * top_k + slot]
                hg_vec = y_hg_unfin[p_idx].cpu()
                ref_vec = exp_info["fc2_bf16_vec"]
                m_e = row_metrics(hg_vec, ref_vec)
                per_exp.append({
                    "slot": slot,
                    "expert": exp_info["expert"],
                    "weight": exp_info["weight"],
                    "fc1_max": exp_info["fc1_max"],
                    "sw_max": exp_info["sw_max"],
                    "fc2_max": exp_info["fc2_max"],
                    "fc2_vs_fp64_ref": m_e,
                })
            stage_fc2_audit[f"pos{r_idx}"] = per_exp

        # ---- PATH 3: Real vLLM 0.35.0 weight_loader + adapter for A_auto, B_triton, C_hypergemm ----
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import set_forward_context

        vllm_results = {}
        for tag, backend, rmode, det in [
            ("vllm_C_fp32_det", "hypergemm", "fp32_det", True),
            ("vllm_C_bf16_atomic", "hypergemm", "bf16_atomic", False),
            ("vllm_B_triton", "triton", None, None),
            ("vllm_A_auto_deepgemm", "auto", None, None),
        ]:
            moe, re_mod, vllm_cfg, info = build_and_load_real_vllm_layer(
                sf, 0, backend, cfg, device, reduction_mode=rmode, deterministic=det
            )
            pre_w13, pre_w2, pre_w13s, pre_w2s = info.pop("_pre_tensors")
            layout_audit = {
                "w13_matches_raw_gate_up_exact": bool(torch.equal(pre_w13.view(torch.uint8), w1_raw.view(torch.uint8))),
                "w2_matches_raw_exact": bool(torch.equal(pre_w2.view(torch.uint8), w2_raw.view(torch.uint8))),
                "w13s_matches_raw_exact": bool(torch.equal(pre_w13s, w1s_raw)),
                "w2s_matches_raw_exact": bool(torch.equal(pre_w2s, w2s_raw)),
            }

            with set_current_vllm_config(vllm_cfg), set_forward_context(None, vllm_cfg):
                # 3a: Fixed external routing (identical topk_ids & topk_weights!)
                y_fixed = re_mod.quant_method.apply(
                    re_mod, x_moe, topk_weights, topk_ids, None, None
                )
                # 3b: End-to-end vLLM moe(x_moe, router_logits) (uses vLLM's own GateLinear + topkGating!)
                y_e2e_vllm = moe(x_moe, x_moe)
            torch.cuda.synchronize()

            # Check also vLLM's internal topk_ids vs our FP32 router
            vllm_results[tag] = {
                "meta": info,
                "weight_loader_layout_audit": layout_audit,
                "fixed_routing_all_rows_vs_fp64_quant": row_metrics(y_fixed, y_ref_q),
                "fixed_routing_all_rows_vs_fp64_unquant": row_metrics(y_fixed, y_ref_u),
                "fixed_routing_pos0_vs_fp64_quant": row_metrics(y_fixed[0], y_ref_q[0]),
                "fixed_routing_pos0_vs_fp64_unquant": row_metrics(y_fixed[0], y_ref_u[0]),
                "fixed_routing_pos2_vs_fp64_quant": row_metrics(y_fixed[2], y_ref_q[2]),
                "fixed_routing_pos2_vs_fp64_unquant": row_metrics(y_fixed[2], y_ref_u[2]),
                "fixed_vs_direct_hg_fp32_det_all": row_metrics(y_fixed, y_hg_det),
                "fixed_vs_direct_hg_fp32_det_bitwise": bool(torch.equal(y_fixed, y_hg_det)),
                "e2e_vllm_router_vs_fixed_routing_all": row_metrics(y_e2e_vllm, y_fixed),
                "e2e_vllm_router_vs_fixed_routing_pos0": row_metrics(y_e2e_vllm[0], y_fixed[0]),
            }
            del moe, re_mod
            torch.cuda.empty_cache()

        # Also check vLLM Triton with VLLM_USE_DEEP_GEMM_E8M0=0 (exact FP32 act quant vs UE8M0 act quant!)
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
        q_vllm_ue8m0, s_vllm_ue8m0 = per_token_group_quant_fp8(x_moe, 128, use_ue8m0=True)
        q_vllm_fp32, s_vllm_fp32 = per_token_group_quant_fp8(x_moe, 128, use_ue8m0=False)
        deq_ue8m0 = (q_vllm_ue8m0.to(torch.float32).reshape(len(seq0_prompt_ids), H // 128, 128) * s_vllm_ue8m0[:, :, None]).reshape(len(seq0_prompt_ids), H)
        deq_fp32 = (q_vllm_fp32.to(torch.float32).reshape(len(seq0_prompt_ids), H // 128, 128) * s_vllm_fp32[:, :, None]).reshape(len(seq0_prompt_ids), H)
        q_ref64, s_ref32 = fp8_e4m3_quant_1x128_fp64_ref(x_moe)
        deq_ref = (q_ref64.to(torch.float32).reshape(len(seq0_prompt_ids), H // 128, 128) * s_ref32[:, :, None]).reshape(len(seq0_prompt_ids), H)

        input_quant_audit = {
            "pos0_vllm_fp32_vs_hg_ref_deq": row_metrics(deq_fp32[0], deq_ref[0]),
            "pos0_vllm_ue8m0_vs_hg_ref_deq": row_metrics(deq_ue8m0[0], deq_ref[0]),
            "pos0_hg_ref_deq_vs_unquant": row_metrics(deq_ref[0], x_moe[0]),
            "pos0_vllm_ue8m0_deq_vs_unquant": row_metrics(deq_ue8m0[0], x_moe[0]),
            "pos2_hg_ref_deq_vs_unquant": row_metrics(deq_ref[2], x_moe[2]),
            "pos2_vllm_ue8m0_deq_vs_unquant": row_metrics(deq_ue8m0[2], x_moe[2]),
            "pos0_scales_hg_fp32_minmax": [float(s_ref32[0].min()), float(s_ref32[0].max())],
            "pos0_scales_vllm_ue8m0_minmax": [float(s_vllm_ue8m0[0].min()), float(s_vllm_ue8m0[0].max())],
        }

    out = {
        "provenance": {
            "model": "Qwen/Qwen3-30B-A3B-FP8",
            "revision": "d206ba732169f29bb77fbf80fc2c4b81d4d30782",
            "source_shard": "model-00001-of-00007.safetensors",
            "input_origin": "LOCAL_RECONSTRUCTED_LAYER0_FROM_REAL_CHECKPOINT",
            "cloud_intermediates_available": False,
            "cannot_reproduce_bit_exact_from_cloud": [
                "Cloud vLLM FlashAttention/DeepGemm QKV/O attention outputs (BF16/FP8 UE8M0 rounding)",
                "Actual cloud dynamic batching T during Stage 1/2/3 teacher-forcing",
            ],
        },
        "raw_checkpoint_shapes": raw_shapes,
        "layer0_act_stats_seq0": act_stats,
        "input_quant_stage0_audit": input_quant_audit,
        "path1_quant_vs_unquant_all": row_metrics(y_ref_q, y_ref_u),
        "path1_quant_vs_unquant_pos0": row_metrics(y_ref_q[0], y_ref_u[0]),
        "path1_quant_vs_unquant_pos2": row_metrics(y_ref_q[2], y_ref_u[2]),
        "path2_direct_hg_fp32_det": {
            "all_vs_fp64_quant": row_metrics(y_hg_det, y_ref_q),
            "all_vs_fp64_unquant": row_metrics(y_hg_det, y_ref_u),
            "pos0_vs_fp64_quant": row_metrics(y_hg_det[0], y_ref_q[0]),
            "pos0_vs_fp64_unquant": row_metrics(y_hg_det[0], y_ref_u[0]),
            "pos2_vs_fp64_quant": row_metrics(y_hg_det[2], y_ref_q[2]),
            "repeat_bitwise_equal": bool(torch.equal(y_hg_det, y_hg_det_rep)),
        },
        "path2_direct_hg_bf16_atomic": {
            "all_vs_fp64_quant": row_metrics(y_hg_bf16, y_ref_q),
            "pos0_vs_fp64_quant": row_metrics(y_hg_bf16[0], y_ref_q[0]),
        },
        "stage_fc2_per_expert_audit": stage_fc2_audit,
        "path3_real_vllm_backends": vllm_results,
    }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== STAGE 0 INPUT QUANT AUDIT ===")
    for k, v in input_quant_audit.items():
        if isinstance(v, dict):
            print(f"  {k:34s}: rel_l2={v['rel_l2']:.4e} max_abs={v['max_abs']:.4e}")
        else:
            print(f"  {k:34s}: {v}")

    print("\n=== 3-PATH REAL LAYER-0 COMPARISON SUMMARY (seq=0 prompt, 14 tokens) ===")
    print(f"  Path 1a vs 1b (quant vs unquant): all rel_l2={out['path1_quant_vs_unquant_all']['rel_l2']:.4e} | pos0={out['path1_quant_vs_unquant_pos0']['rel_l2']:.4e} | pos2={out['path1_quant_vs_unquant_pos2']['rel_l2']:.4e}")
    p2 = out["path2_direct_hg_fp32_det"]
    print(f"  Path 2  Direct HG fp32_det      : vs_quant all={p2['all_vs_fp64_quant']['rel_l2']:.4e} pos0={p2['pos0_vs_fp64_quant']['rel_l2']:.4e} pos2={p2['pos2_vs_fp64_quant']['rel_l2']:.4e} | vs_unquant pos0={p2['pos0_vs_fp64_unquant']['rel_l2']:.4e} | det_eq={p2['repeat_bitwise_equal']}")
    for tag, vr in vllm_results.items():
        la = vr["weight_loader_layout_audit"]
        print(
            f"  Path 3  {tag:22s}  : vs_quant all={vr['fixed_routing_all_rows_vs_fp64_quant']['rel_l2']:.4e} "
            f"pos0={vr['fixed_routing_pos0_vs_fp64_quant']['rel_l2']:.4e} pos2={vr['fixed_routing_pos2_vs_fp64_quant']['rel_l2']:.4e} | "
            f"vs_unquant pos0={vr['fixed_routing_pos0_vs_fp64_unquant']['rel_l2']:.4e} | "
            f"vs_direct_HG_bit_eq={vr['fixed_vs_direct_hg_fp32_det_bitwise']} | "
            f"e2e_vs_fixed={vr['e2e_vllm_router_vs_fixed_routing_all']['rel_l2']:.4e} | "
            f"layout_ok={all(la.values())}"
        )

    print("\n=== STAGE 2 (FC2 PER-EXPERT, do_finalize=False) AUDIT AT pos=0 ===")
    for pe in stage_fc2_audit["pos0"]:
        m = pe["fc2_vs_fp64_ref"]
        print(f"  slot={pe['slot']} expert={pe['expert']:3d} w={pe['weight']:.4f} | fc1_max={pe['fc1_max']:.3f} sw_max={pe['sw_max']:.3f} fc2_max={pe['fc2_max']:.3f} | rel_l2={m['rel_l2']:.4e} max_abs={m['max_abs']:.4e}")


if __name__ == "__main__":
    main()
