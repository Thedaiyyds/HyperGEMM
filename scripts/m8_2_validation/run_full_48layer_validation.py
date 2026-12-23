#!/usr/bin/env python3
"""M8.2 Full-Depth (48-Layer) Local Streaming Numerical Validation Harness.

Streams real Qwen/Qwen3-30B-A3B-FP8 (revision d206ba732169f29bb77fbf80fc2c4b81d4d30782)
layer-by-layer from Layer 0 through Layer 47 on RTX 5060 Ti 16 GB via safetensors
shard-by-shard mmap loading + per-layer GPU allocation & release.

Evaluates ALL 8 M7 sequences (4 A-sequences + 4 B-sequences = 1,160 tokens total),
covering:
  - All 4 original M7 prompts (exact causal attention prefixes)
  - All 3 M8.1 pinned anomalous cases with full fixed causal prefixes:
      * Case 1: A_seq0 pos=1 (predictor pos=0 'Ex' -> target 'plain')
      * Case 2: B_seq1 pos=137 (predictor pos=136 ' standard' -> target ' approach')
      * Case 3: A_seq3 pos=78 (predictor pos=77 'fl' -> target '_down')
  - All 576 A-sequence and 576 B-sequence teacher-forcing positions.

Non-MoE path (embed_tokens, input_layernorm, block-dequant FP32 q/k/v/o_proj -> BF16,
QK-RMSNorm, RoPE, causal FP32 GQA attention, residual, post_attention_layernorm,
FP32 mlp.gate router) is 100% IDENTICAL across all compared MoE backends.

Three modes executed in a single layer-major pass over the 48-layer checkpoint:
  1. same_input_per_layer : Isolated single-layer MoE error on identical Ref_HighPrec inputs/routing.
  2. fixed_routing_48L    : Full 48-layer hidden-state propagation forcing Ref_HighPrec (topk_ids, topk_weights).
  3. natural_routing_48L  : Full 48-layer self-evolving propagation with each backend's own router decisions.

Because vLLM caches `is_deep_gemm_e8m0_used()` and `DeepGemmQuantScaleFMT._oracle_cache`
per process, run two clean isolated passes:
  - Pass 1 (--pass-mode e8m0_on , VLLM_USE_DEEP_GEMM_E8M0=1):
      Ref_HighPrec, Ref_BlockFP8, C_HyperGEMM_fp32_det, C_HyperGEMM_bf16_atomic,
      B_Triton_UE8M0_ON, A_DeepGEMM_UE8M0_ON
  - Pass 2 (--pass-mode e8m0_off, VLLM_USE_DEEP_GEMM_E8M0=0):
      B_Triton_UE8M0_OFF (consumes Ref_HighPrec canonical tensors saved by Pass 1)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

import hypergemm  # noqa: F401

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "m8_1_rca"))
from task2_3_real_layer0_3path import _ensure_vllm_dist_init, dequant_block_fp8, rms_norm
from task4_branch_and_perm import fp8_e4m3_quant_1x128_fp64_ref, row_metrics


class ShardedSafetensorsReader:
    """Lazy mmap reader across multi-shard safetensors with bounded open handles."""

    def __init__(self, snapshot_dir: str, max_open_shards: int = 2) -> None:
        self.snapshot_dir = snapshot_dir
        idx_path = os.path.join(snapshot_dir, "model.safetensors.index.json")
        self.index = json.load(open(idx_path, "r", encoding="utf-8"))
        self.weight_map: Dict[str, str] = self.index["weight_map"]
        self.max_open_shards = max_open_shards
        self._handles: Dict[str, Any] = {}
        self._lru: List[str] = []

    def available_shards(self) -> List[str]:
        shards = sorted(set(self.weight_map.values()))
        return [s for s in shards if os.path.exists(os.path.join(self.snapshot_dir, s))]

    def missing_shards(self) -> List[str]:
        shards = sorted(set(self.weight_map.values()))
        return [s for s in shards if not os.path.exists(os.path.join(self.snapshot_dir, s))]

    def _get_handle(self, shard_name: str) -> Any:
        if shard_name in self._handles:
            self._lru.remove(shard_name)
            self._lru.append(shard_name)
            return self._handles[shard_name]
        while len(self._lru) >= self.max_open_shards:
            old = self._lru.pop(0)
            h = self._handles.pop(old)
            del h
        path = os.path.join(self.snapshot_dir, shard_name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing safetensors shard: {path}")
        handle = safe_open(path, framework="pt", device="cpu")
        self._handles[shard_name] = handle
        self._lru.append(shard_name)
        return handle

    def get_tensor(self, key: str) -> torch.Tensor:
        shard_name = self.weight_map[key]
        return self._get_handle(shard_name).get_tensor(key)

    def close(self) -> None:
        self._handles.clear()
        self._lru.clear()


def apply_rope(x: torch.Tensor, positions: torch.Tensor, rope_theta: float = 1000000.0) -> torch.Tensor:
    T, Hn, D = x.shape
    half = D // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float64) / D))
    angles = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    cos = torch.cos(angles).to(torch.float32)[:, None, :]
    sin = torch.sin(angles).to(torch.float32)[:, None, :]
    xf = x.to(torch.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class LayerNonMoEWeights:
    """Loaded once per layer on GPU and shared across all sequences and all MoE backends."""

    def __init__(self, reader: ShardedSafetensorsReader, layer_idx: int, device: torch.device) -> None:
        p = f"model.layers.{layer_idx}"
        self.in_norm_w = reader.get_tensor(f"{p}.input_layernorm.weight").to(device)
        self.q_w = dequant_block_fp8(
            reader.get_tensor(f"{p}.self_attn.q_proj.weight").to(device),
            reader.get_tensor(f"{p}.self_attn.q_proj.weight_scale_inv").to(device),
        ).to(torch.float32)
        self.k_w = dequant_block_fp8(
            reader.get_tensor(f"{p}.self_attn.k_proj.weight").to(device),
            reader.get_tensor(f"{p}.self_attn.k_proj.weight_scale_inv").to(device),
        ).to(torch.float32)
        self.v_w = dequant_block_fp8(
            reader.get_tensor(f"{p}.self_attn.v_proj.weight").to(device),
            reader.get_tensor(f"{p}.self_attn.v_proj.weight_scale_inv").to(device),
        ).to(torch.float32)
        self.o_w = dequant_block_fp8(
            reader.get_tensor(f"{p}.self_attn.o_proj.weight").to(device),
            reader.get_tensor(f"{p}.self_attn.o_proj.weight_scale_inv").to(device),
        ).to(torch.float32)
        self.q_norm_w = reader.get_tensor(f"{p}.self_attn.q_norm.weight").to(device)
        self.k_norm_w = reader.get_tensor(f"{p}.self_attn.k_norm.weight").to(device)
        self.post_norm_w = reader.get_tensor(f"{p}.post_attention_layernorm.weight").to(device)
        self.gate_w = reader.get_tensor(f"{p}.mlp.gate.weight").to(device)


def run_pre_moe_batch(
    nw: LayerNonMoEWeights,
    h_seqs: List[torch.Tensor],  # list of [L_s, H] bf16
    cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Run identical Qwen3 Attention + Norms + Router independently per sequence, return stacked flat views."""
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg.get("rope_theta", 1000000.0))
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    top_k = int(cfg["num_experts_per_tok"])
    norm_topk = bool(cfg.get("norm_topk_prob", True))
    groups = n_q // n_kv

    res_list: List[torch.Tensor] = []
    xmoe_list: List[torch.Tensor] = []
    ids_list: List[torch.Tensor] = []
    wts_list: List[torch.Tensor] = []
    margin_list: List[torch.Tensor] = []
    top9_ids_list: List[torch.Tensor] = []
    top9_logits_list: List[torch.Tensor] = []

    for h_in in h_seqs:
        T = h_in.shape[0]
        x_norm = rms_norm(h_in, nw.in_norm_w, eps)
        x_norm_f = x_norm.to(torch.float32)
        q = F.linear(x_norm_f, nw.q_w).to(torch.bfloat16).view(T, n_q, head_dim)
        k = F.linear(x_norm_f, nw.k_w).to(torch.bfloat16).view(T, n_kv, head_dim)
        v = F.linear(x_norm_f, nw.v_w).to(torch.bfloat16).view(T, n_kv, head_dim)

        q = rms_norm(q, nw.q_norm_w, eps)
        k = rms_norm(k, nw.k_norm_w, eps)

        pos = torch.arange(T, device=device)
        q = apply_rope(q, pos, rope_theta)
        k = apply_rope(k, pos, rope_theta)

        k_rep = k.repeat_interleave(groups, dim=1)
        v_rep = v.repeat_interleave(groups, dim=1)
        qf = q.permute(1, 0, 2).to(torch.float32)
        kf = k_rep.permute(1, 0, 2).to(torch.float32)
        vf = v_rep.permute(1, 0, 2).to(torch.float32)
        scores = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(head_dim)
        causal = torch.triu(torch.ones((T, T), device=device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0), float("-inf"))
        attn_probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_probs, vf).permute(1, 0, 2).contiguous().view(T, n_q * head_dim).to(torch.bfloat16)

        o_out = F.linear(attn_out.to(torch.float32), nw.o_w).to(torch.bfloat16)
        res_post = (h_in.to(torch.float32) + o_out.to(torch.float32)).to(torch.bfloat16)
        x_moe = rms_norm(res_post, nw.post_norm_w, eps)

        router_logits = F.linear(x_moe.to(torch.float32), nw.gate_w.to(torch.float32))
        probs = torch.softmax(router_logits, dim=-1)
        top9_vals, top9_idx = torch.topk(router_logits, k=top_k + 1, dim=-1)
        topk_probs, topk_ids = torch.topk(probs, k=top_k, dim=-1)
        topk_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True) if norm_topk else topk_probs

        res_list.append(res_post)
        xmoe_list.append(x_moe)
        ids_list.append(topk_ids.to(torch.int32))
        wts_list.append(topk_weights.to(torch.float32))
        margin_list.append(top9_vals[:, top_k - 1] - top9_vals[:, top_k])
        top9_ids_list.append(top9_idx.to(torch.int32))
        top9_logits_list.append(top9_vals.to(torch.float32))

    return {
        "res_seqs": res_list,
        "xmoe_seqs": xmoe_list,
        "ids_seqs": ids_list,
        "wts_seqs": wts_list,
        "margin_seqs": margin_list,
        "top9_ids_seqs": top9_ids_list,
        "top9_logits_seqs": top9_logits_list,
    }


def load_raw_layer_experts_sharded(
    reader: ShardedSafetensorsReader, layer_idx: int, E: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    p = f"model.layers.{layer_idx}.mlp.experts"
    w1_list, w1s_list, w2_list, w2s_list = [], [], [], []
    for e in range(E):
        gw = reader.get_tensor(f"{p}.{e}.gate_proj.weight")
        gs = reader.get_tensor(f"{p}.{e}.gate_proj.weight_scale_inv")
        uw = reader.get_tensor(f"{p}.{e}.up_proj.weight")
        us = reader.get_tensor(f"{p}.{e}.up_proj.weight_scale_inv")
        dw = reader.get_tensor(f"{p}.{e}.down_proj.weight")
        ds = reader.get_tensor(f"{p}.{e}.down_proj.weight_scale_inv")
        w1_list.append(torch.cat([gw, uw], dim=0))
        w1s_list.append(torch.cat([gs, us], dim=0))
        w2_list.append(dw)
        w2s_list.append(ds)
    w1 = torch.stack(w1_list, dim=0).to(device).contiguous()
    w1_s = torch.stack(w1s_list, dim=0).to(device=device, dtype=torch.float32).contiguous()
    w2 = torch.stack(w2_list, dim=0).to(device).contiguous()
    w2_s = torch.stack(w2s_list, dim=0).to(device=device, dtype=torch.float32).contiguous()
    return w1, w2, w1_s, w2_s


def fp64_moe_ref_vectorized(
    x_bf16: torch.Tensor,       # [T, H]
    w1_fp8: torch.Tensor,       # [E, 2I, H]
    w2_fp8: torch.Tensor,       # [E, H, I]
    w1_s: torch.Tensor,         # [E, 2I//128, H//128]
    w2_s: torch.Tensor,         # [E, H//128, I//128]
    topk_ids: torch.Tensor,     # [T, K] int32
    topk_weights: torch.Tensor, # [T, K] fp32
    *,
    mode: str,                  # "highprec" or "blockfp8" or "both"
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Expert-grouped exact FP64 GPU reference (matches scalar fp64_moe_ref to <1e-13)."""
    device = x_bf16.device
    T, H = x_bf16.shape
    E, two_I, _ = w1_fp8.shape
    I = two_I // 2
    K_top = topk_ids.shape[1]

    do_u = mode in ("highprec", "both")
    do_q = mode in ("blockfp8", "both")

    if do_u:
        x_u64 = x_bf16.to(torch.float64)
        out_u = torch.zeros((T, H), dtype=torch.float64, device=device)
    if do_q:
        a1_q64, a1_s32 = fp8_e4m3_quant_1x128_fp64_ref(x_bf16, eps=eps)
        a1_deq64 = (a1_q64.view(T, H // 128, 128) * a1_s32.to(torch.float64).unsqueeze(-1)).view(T, H)
        out_q = torch.zeros((T, H), dtype=torch.float32, device=device)

    flat_ids = topk_ids.reshape(-1)
    flat_tok = torch.arange(T, device=device, dtype=torch.long).unsqueeze(1).expand(T, K_top).reshape(-1)
    flat_wt = topk_weights.to(torch.float32).reshape(-1)

    order = torch.argsort(flat_ids, stable=True)
    sorted_e = flat_ids[order]
    sorted_tok = flat_tok[order]
    sorted_wt = flat_wt[order]

    counts = torch.bincount(sorted_e.to(torch.long), minlength=E).cpu().tolist()
    offset = 0
    for e in range(E):
        cnt = counts[e]
        if cnt == 0:
            continue
        tok_idx = sorted_tok[offset : offset + cnt]
        wt_e = sorted_wt[offset : offset + cnt]
        offset += cnt

        w1_deq = (
            w1_fp8[e].to(torch.float64).reshape(two_I // 128, 128, H // 128, 128)
            * w1_s[e].to(torch.float64)[:, None, :, None]
        ).reshape(two_I, H)
        w2_deq = (
            w2_fp8[e].to(torch.float64).reshape(H // 128, 128, I // 128, 128)
            * w2_s[e].to(torch.float64)[:, None, :, None]
        ).reshape(H, I)

        if do_u:
            fc1_u = torch.matmul(x_u64[tok_idx], w1_deq.t())  # [cnt, 2I] fp64
            gu, uu = fc1_u[:, :I], fc1_u[:, I:]
            sw_u = (gu / (1.0 + torch.exp(-gu))) * uu
            fc2_u = torch.matmul(sw_u, w2_deq.t())            # [cnt, H] fp64
            out_u.index_add_(0, tok_idx, fc2_u * wt_e.to(torch.float64).unsqueeze(1))

        if do_q:
            fc1_q = torch.matmul(a1_deq64[tok_idx], w1_deq.t())  # [cnt, 2I] fp64
            gq = fc1_q[:, :I].to(torch.float32)
            uq = fc1_q[:, I:].to(torch.float32)
            sw_q = (gq / (1.0 + torch.exp(-gq))) * uq
            a2_q64, a2_s32 = fp8_e4m3_quant_1x128_fp64_ref(sw_q, eps=eps)
            a2_deq64 = (a2_q64.view(cnt, I // 128, 128) * a2_s32.to(torch.float64).unsqueeze(-1)).view(cnt, I)
            fc2_q = torch.matmul(a2_deq64, w2_deq.t())           # [cnt, H] fp64
            fc2_bf16_as_f32 = fc2_q.to(torch.bfloat16).to(torch.float32)
            out_q.index_add_(0, tok_idx, fc2_bf16_as_f32 * wt_e.unsqueeze(1))

    res: Dict[str, torch.Tensor] = {}
    if do_u:
        res["out_highprec_fp64"] = out_u
        res["out_highprec_bf16"] = out_u.to(torch.bfloat16)
    if do_q:
        res["out_blockfp8_fp32"] = out_q
        res["out_blockfp8_bf16"] = out_q.to(torch.bfloat16)
    return res


def build_vllm_layer_from_raw(
    w1_raw: torch.Tensor,   # [E, 2I, H] fp8 (gate_up)
    w2_raw: torch.Tensor,   # [E, H, I] fp8
    w1s_raw: torch.Tensor,  # [E, 2I//128, H//128] fp32
    w2s_raw: torch.Tensor,  # [E, H//128, I//128] fp32
    gate_w: torch.Tensor,   # [E, H] bf16
    layer_idx: int,
    moe_backend: str,
    cfg: Dict[str, Any],
    device: torch.device,
    *,
    reduction_mode: Optional[str] = None,
    deterministic: Optional[bool] = None,
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """Build real vLLM 0.35.0 FusedMoEFactory & load weights via real RoutedExperts.weight_loader."""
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
            gate.weight.copy_(gate_w)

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
        # Copy raw checkpoint weights into vLLM parameters (verified byte-identical to weight_loader on L0 in M8.1;
        # use real weight_loader on layer 0 & layer 47 for extra end-to-end audit and direct copy on interior layers
        # to save 48 * 768 Python dispatches while keeping exact bit-identical tensors).
        if layer_idx in (0, 47):
            w13_param = re_mod.w13_weight
            w2_param = re_mod.w2_weight
            w13s_param = re_mod.w13_weight_scale_inv
            w2s_param = re_mod.w2_weight_scale_inv
            Ib = I // 128
            for e in range(E):
                w13_param.weight_loader(w13_param, w1_raw[e, :I], f"{p}.experts.{e}.gate_proj.weight", "w1", e)
                w13_param.weight_loader(w13_param, w1_raw[e, I:], f"{p}.experts.{e}.up_proj.weight", "w3", e)
                w2_param.weight_loader(w2_param, w2_raw[e], f"{p}.experts.{e}.down_proj.weight", "w2", e)
                w13s_param.weight_loader(w13s_param, w1s_raw[e, :Ib], f"{p}.experts.{e}.gate_proj.weight_scale_inv", "w1", e)
                w13s_param.weight_loader(w13s_param, w1s_raw[e, Ib:], f"{p}.experts.{e}.up_proj.weight_scale_inv", "w3", e)
                w2s_param.weight_loader(w2s_param, w2s_raw[e], f"{p}.experts.{e}.down_proj.weight_scale_inv", "w2", e)
        else:
            with torch.no_grad():
                re_mod.w13_weight.data.copy_(w1_raw)
                re_mod.w2_weight.data.copy_(w2_raw)
                re_mod.w13_weight_scale_inv.data.copy_(w1s_raw)
                re_mod.w2_weight_scale_inv.data.copy_(w2s_raw)

        re_mod.quant_method.process_weights_after_loading(re_mod)

    qm = re_mod.quant_method
    fe = qm.moe_kernel.fused_experts
    info = {
        "actual_fp8_backend": str(qm.fp8_backend),
        "experts_cls": type(fe).__name__,
        "post_w13s_dtype": str(re_mod.w13_weight_scale_inv.dtype),
        "post_w13s_shape": list(re_mod.w13_weight_scale_inv.shape),
    }
    return moe, re_mod, vllm_cfg, info


def load_m7_sequences(quality_dir: str) -> List[Dict[str, Any]]:
    tfA = json.load(open(os.path.join(quality_dir, "tf_A_native_auto.json")))
    tfB = json.load(open(os.path.join(quality_dir, "tf_B_triton.json")))
    gA = json.load(open(os.path.join(quality_dir, "greedy_A_native_auto.json")))
    gB = json.load(open(os.path.join(quality_dir, "greedy_B_triton.json")))
    seqs: List[Dict[str, Any]] = []
    for i in range(4):
        seqs.append({
            "name": f"A_seq{i}",
            "owner": "A",
            "seq_idx": i,
            "prompt_len": len(gA[i]["prompt_token_ids"]),
            "token_ids": list(tfA[i]["token_ids"]),
        })
    for i in range(4):
        seqs.append({
            "name": f"B_seq{i}",
            "owner": "B",
            "seq_idx": i,
            "prompt_len": len(gB[i]["prompt_token_ids"]),
            "token_ids": list(tfB[i]["token_ids"]),
        })
    return seqs


def _seq_pos_set_flip_stats(
    cand_ids_seqs: List[torch.Tensor],
    ref_ids_seqs: List[torch.Tensor],
    ref_margin_seqs: List[torch.Tensor],
    cand_margin_seqs: List[torch.Tensor],
    seq_meta: List[Dict[str, Any]],
) -> Dict[str, Any]:
    total_tokens = 0
    total_flips = 0
    per_seq_flips: Dict[str, int] = {}
    tracked_positions: Dict[str, Dict[str, Any]] = {}
    # Pin exact predictor positions of the 3 cases + 4 prompts pos=0:
    # A_seq0 pos=0 (Case 1), A_seq1 pos=0, A_seq2 pos=0, A_seq3 pos=0, A_seq3 pos=77 (Case 3), B_seq1 pos=136 (Case 2)
    pin_map = {
        ("A_seq0", 0): "case1_A_seq0_pred0",
        ("A_seq1", 0): "prompt1_A_seq1_pred0",
        ("A_seq2", 0): "prompt2_A_seq2_pred0",
        ("A_seq3", 0): "prompt3_A_seq3_pred0",
        ("A_seq3", 77): "case3_A_seq3_pred77",
        ("B_seq1", 136): "case2_B_seq1_pred136",
        ("A_seq0", 1): "ctrl_A_seq0_pred1",
    }
    first_flip_examples = []
    for s_i, meta in enumerate(seq_meta):
        sname = meta["name"]
        c_ids = cand_ids_seqs[s_i].cpu().tolist()
        r_ids = ref_ids_seqs[s_i].cpu().tolist()
        r_m = ref_margin_seqs[s_i].cpu().tolist()
        c_m = cand_margin_seqs[s_i].cpu().tolist()
        s_flips = 0
        for t in range(len(c_ids)):
            total_tokens += 1
            sc, sr = set(c_ids[t]), set(r_ids[t])
            is_flip = sc != sr
            if is_flip:
                s_flips += 1
                total_flips += 1
                if len(first_flip_examples) < 8:
                    first_flip_examples.append({
                        "seq": sname,
                        "pos": t,
                        "overlap": len(sc & sr),
                        "ref_margin_8_9": float(r_m[t]),
                        "cand_margin_8_9": float(c_m[t]),
                        "only_ref": sorted(sr - sc),
                        "only_cand": sorted(sc - sr),
                    })
            key = (sname, t)
            if key in pin_map:
                tracked_positions[pin_map[key]] = {
                    "exact_set_match": not is_flip,
                    "overlap": len(sc & sr),
                    "ref_margin_8_9": float(r_m[t]),
                    "cand_margin_8_9": float(c_m[t]),
                    "ref_top8": r_ids[t],
                    "cand_top8": c_ids[t],
                }
        per_seq_flips[sname] = s_flips
    return {
        "total_tokens": total_tokens,
        "total_flips": total_flips,
        "per_seq_flips": per_seq_flips,
        "tracked_positions": tracked_positions,
        "sample_flips": first_flip_examples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot-dir", default=os.environ.get("HYPERGEMM_QWEN3_SNAPSHOT_DIR", ""))
    ap.add_argument("--quality-dir", default=os.environ.get("HYPERGEMM_M7_QUALITY_DIR", ""))
    ap.add_argument("--pass-mode", choices=["e8m0_on", "e8m0_off"], required=True)
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--scratch-dir", default=os.path.join(tempfile.gettempdir(), "hypergemm_m8_2_state"))
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    if not args.snapshot_dir:
        ap.error("--snapshot-dir or HYPERGEMM_QWEN3_SNAPSHOT_DIR is required")
    if not args.quality_dir:
        ap.error("--quality-dir or HYPERGEMM_M7_QUALITY_DIR is required")

    # Enforce clean env BEFORE importing vLLM deep_gemm oracle
    if args.pass_mode == "e8m0_on":
        os.environ["VLLM_USE_DEEP_GEMM_E8M0"] = "1"
    else:
        os.environ["VLLM_USE_DEEP_GEMM_E8M0"] = "0"

    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.utils.deep_gemm import DeepGemmQuantScaleFMT, is_deep_gemm_e8m0_used

    device = torch.device("cuda:0")
    cfg = json.load(open(os.path.join(args.snapshot_dir, "config.json")))
    E = int(cfg["num_experts"])
    reader = ShardedSafetensorsReader(args.snapshot_dir, max_open_shards=2)
    os.makedirs(args.scratch_dir, exist_ok=True)

    if args.num_layers == 48 and reader.missing_shards():
        raise FileNotFoundError(f"Missing shards for 48-layer run: {reader.missing_shards()}")

    seq_meta = load_m7_sequences(args.quality_dir)
    seq_lens = [len(s["token_ids"]) for s in seq_meta]
    print(f"[{args.pass_mode}] env E8M0={os.environ['VLLM_USE_DEEP_GEMM_E8M0']} "
          f"is_deep_gemm_e8m0_used={is_deep_gemm_e8m0_used()} scale_fmt={DeepGemmQuantScaleFMT.from_oracle()}", flush=True)
    print(f"[{args.pass_mode}] num_layers={args.num_layers}, num_seqs={len(seq_meta)}, lens={seq_lens}, total_tokens={sum(seq_lens)}", flush=True)

    # Initial token embeddings (identical across all backends)
    embed_w = reader.get_tensor("model.embed_tokens.weight")
    h0_seqs = [
        embed_w[torch.tensor(s["token_ids"], dtype=torch.long)].to(device=device, dtype=torch.bfloat16)
        for s in seq_meta
    ]
    del embed_w

    if args.pass_mode == "e8m0_on":
        backend_specs = [
            ("C_HyperGEMM_fp32_det", "hypergemm", "fp32_det", True),
            ("C_HyperGEMM_bf16_atomic", "hypergemm", "bf16_atomic", False),
            ("B_Triton_UE8M0_ON", "triton", None, None),
            ("A_DeepGEMM_UE8M0_ON", "auto", None, None),
        ]
        all_backends = ["Ref_HighPrec", "Ref_BlockFP8"] + [b[0] for b in backend_specs]
    else:
        backend_specs = [
            ("B_Triton_UE8M0_OFF", "triton", None, None),
        ]
        all_backends = ["B_Triton_UE8M0_OFF"]

    # State dictionaries:
    #   streams_nat[bname] = list of [L_s, H] bf16 (natural routing)
    #   streams_fix[bname] = list of [L_s, H] bf16 (fixed Ref_HighPrec routing at every layer)
    streams_nat: Dict[str, List[torch.Tensor]] = {b: [t.clone() for t in h0_seqs] for b in all_backends}
    streams_fix: Dict[str, List[torch.Tensor]] = {b: [t.clone() for t in h0_seqs] for b in all_backends}

    # Pass 1 saves Ref_HighPrec per-layer canonical tensors to individual layer files in scratch
    # (~27 MB/layer) so peak host RAM stays bounded (<300 MB) across all 48 layers.
    ref_layer_dir = os.path.join(args.scratch_dir, f"ref_canonical_L{args.num_layers}")
    os.makedirs(ref_layer_dir, exist_ok=True)
    if args.pass_mode == "e8m0_off":
        probe_p = os.path.join(ref_layer_dir, "layer_00.pt")
        if not os.path.exists(probe_p):
            raise FileNotFoundError(f"Run e8m0_on pass first to create {probe_p}")

    layer_reports: List[Dict[str, Any]] = []
    first_flip_summary: Dict[str, Dict[str, Any]] = {}
    backend_dispatch_audit: Dict[str, Dict[str, Any]] = {}

    t_start = time.time()
    for l in range(args.num_layers):
        tl0 = time.time()
        nw = LayerNonMoEWeights(reader, l, device)
        w1_raw, w2_raw, w1s_raw, w2s_raw = load_raw_layer_experts_sharded(reader, l, E, device)

        # --- Step A: Canonical Ref_HighPrec & Ref_BlockFP8 (Pass 1) or load cached Ref (Pass 2) ---
        if args.pass_mode == "e8m0_on":
            pre_u = run_pre_moe_batch(nw, streams_nat["Ref_HighPrec"], cfg, device)
            pre_q_nat = run_pre_moe_batch(nw, streams_nat["Ref_BlockFP8"], cfg, device)
            pre_q_fix = run_pre_moe_batch(nw, streams_fix["Ref_BlockFP8"], cfg, device)

            # Same-input fixed-routing references on Ref_HighPrec inputs (concatenated across 8 seqs for fast ref)
            ref_x_cat = torch.cat(pre_u["xmoe_seqs"], dim=0)
            ref_ids_cat = torch.cat(pre_u["ids_seqs"], dim=0)
            ref_wts_cat = torch.cat(pre_u["wts_seqs"], dim=0)
            ref_both = fp64_moe_ref_vectorized(ref_x_cat, w1_raw, w2_raw, w1s_raw, w2s_raw, ref_ids_cat, ref_wts_cat, mode="both")
            y_ref_u_cat = ref_both["out_highprec_bf16"]
            y_ref_u_fp64 = ref_both["out_highprec_fp64"]
            y_ref_q_cat = ref_both["out_blockfp8_bf16"]

            # Advance Ref_HighPrec (natural == fixed for Ref_HighPrec)
            y_u_seqs = list(torch.split(y_ref_u_cat, seq_lens, dim=0))
            next_h_u = [(r.to(torch.float32) + y.to(torch.float32)).to(torch.bfloat16) for r, y in zip(pre_u["res_seqs"], y_u_seqs)]
            streams_nat["Ref_HighPrec"] = next_h_u
            streams_fix["Ref_HighPrec"] = [t.clone() for t in next_h_u]

            # Advance Ref_BlockFP8 (natural & fixed-routing)
            q_nat_res = fp64_moe_ref_vectorized(
                torch.cat(pre_q_nat["xmoe_seqs"], dim=0), w1_raw, w2_raw, w1s_raw, w2s_raw,
                torch.cat(pre_q_nat["ids_seqs"], dim=0), torch.cat(pre_q_nat["wts_seqs"], dim=0), mode="blockfp8"
            )
            q_fix_res = fp64_moe_ref_vectorized(
                torch.cat(pre_q_fix["xmoe_seqs"], dim=0), w1_raw, w2_raw, w1s_raw, w2s_raw,
                ref_ids_cat, ref_wts_cat, mode="blockfp8"
            )
            streams_nat["Ref_BlockFP8"] = [
                (r.to(torch.float32) + y.to(torch.float32)).to(torch.bfloat16)
                for r, y in zip(pre_q_nat["res_seqs"], torch.split(q_nat_res["out_blockfp8_bf16"], seq_lens, dim=0))
            ]
            streams_fix["Ref_BlockFP8"] = [
                (r.to(torch.float32) + y.to(torch.float32)).to(torch.bfloat16)
                for r, y in zip(pre_q_fix["res_seqs"], torch.split(q_fix_res["out_blockfp8_bf16"], seq_lens, dim=0))
            ]

            torch.save({
                "xmoe_seqs": [t.cpu() for t in pre_u["xmoe_seqs"]],
                "ids_seqs": [t.cpu() for t in pre_u["ids_seqs"]],
                "wts_seqs": [t.cpu() for t in pre_u["wts_seqs"]],
                "margin_seqs": [t.cpu() for t in pre_u["margin_seqs"]],
                "y_ref_u_bf16": y_ref_u_cat.cpu(),
                "y_ref_q_bf16": y_ref_q_cat.cpu(),
                "h_u_out": [t.cpu() for t in streams_nat["Ref_HighPrec"]],
                "h_q_nat_out": [t.cpu() for t in streams_nat["Ref_BlockFP8"]],
                "h_q_fix_out": [t.cpu() for t in streams_fix["Ref_BlockFP8"]],
                "q_nat_ids_seqs": [t.cpu() for t in pre_q_nat["ids_seqs"]],
                "q_nat_margin_seqs": [t.cpu() for t in pre_q_nat["margin_seqs"]],
            }, os.path.join(ref_layer_dir, f"layer_{l:02d}.pt"))
            ref_u_ids_seqs = pre_u["ids_seqs"]
            ref_u_wts_seqs = pre_u["wts_seqs"]
            ref_u_margin_seqs = pre_u["margin_seqs"]
            ref_q_ids_seqs = pre_q_nat["ids_seqs"]
            ref_q_margin_seqs = pre_q_nat["margin_seqs"]
            h_ref_u_cat = torch.cat(streams_nat["Ref_HighPrec"], dim=0)
            h_ref_q_nat_cat = torch.cat(streams_nat["Ref_BlockFP8"], dim=0)
            h_ref_q_fix_cat = torch.cat(streams_fix["Ref_BlockFP8"], dim=0)
            ref_x_seqs = pre_u["xmoe_seqs"]
        else:
            rec = torch.load(os.path.join(ref_layer_dir, f"layer_{l:02d}.pt"), map_location="cpu", weights_only=False)
            ref_x_seqs = [t.to(device) for t in rec["xmoe_seqs"]]
            ref_u_ids_seqs = [t.to(device) for t in rec["ids_seqs"]]
            ref_u_wts_seqs = [t.to(device) for t in rec["wts_seqs"]]
            ref_u_margin_seqs = [t.to(device) for t in rec["margin_seqs"]]
            ref_q_ids_seqs = [t.to(device) for t in rec["q_nat_ids_seqs"]]
            ref_q_margin_seqs = [t.to(device) for t in rec["q_nat_margin_seqs"]]
            y_ref_u_cat = rec["y_ref_u_bf16"].to(device)
            y_ref_u_fp64 = y_ref_u_cat.to(torch.float64)
            y_ref_q_cat = rec["y_ref_q_bf16"].to(device)
            h_ref_u_cat = torch.cat([t.to(device) for t in rec["h_u_out"]], dim=0)
            h_ref_q_nat_cat = torch.cat([t.to(device) for t in rec["h_q_nat_out"]], dim=0)
            h_ref_q_fix_cat = torch.cat([t.to(device) for t in rec["h_q_fix_out"]], dim=0)

        # Compute pre-MoE for vLLM backends (both natural and fixed-routing streams)
        pre_vllm_nat: Dict[str, Dict[str, Any]] = {}
        pre_vllm_fix: Dict[str, Dict[str, Any]] = {}
        for bname, _, _, _ in backend_specs:
            pre_vllm_nat[bname] = run_pre_moe_batch(nw, streams_nat[bname], cfg, device)
            pre_vllm_fix[bname] = run_pre_moe_batch(nw, streams_fix[bname], cfg, device)

        # Pin flat indices for key positions in the concatenated [1160] view:
        # seq offsets: cumsum of seq_lens
        seq_offsets: Dict[str, int] = {}
        off = 0
        for s_m in seq_meta:
            seq_offsets[s_m["name"]] = off
            off += len(s_m["token_ids"])
        pin_flat = {
            "case1_A_seq0_pred0": seq_offsets["A_seq0"] + 0,
            "prompt1_A_seq1_pred0": seq_offsets["A_seq1"] + 0,
            "prompt2_A_seq2_pred0": seq_offsets["A_seq2"] + 0,
            "prompt3_A_seq3_pred0": seq_offsets["A_seq3"] + 0,
            "case3_A_seq3_pred77": seq_offsets["A_seq3"] + 77,
            "case2_B_seq1_pred136": seq_offsets["B_seq1"] + 136,
            "ctrl_A_seq0_pred1": seq_offsets["A_seq0"] + 1,
        }

        lrep: Dict[str, Any] = {
            "layer": l,
            "same_input_per_layer": {},
            "fixed_routing_48L": {},
            "natural_routing_48L": {},
            "pinned_pos_absmax_ref_highprec": {
                k: float(h_ref_u_cat[idx].abs().max()) for k, idx in pin_flat.items()
            },
        }

        if args.pass_mode == "e8m0_on":
            lrep["same_input_per_layer"]["Ref_BlockFP8"] = {
                "vs_Ref_HighPrec_all": row_metrics(y_ref_q_cat, y_ref_u_fp64),
                "vs_Ref_HighPrec_pins": {k: row_metrics(y_ref_q_cat[idx], y_ref_u_fp64[idx]) for k, idx in pin_flat.items()},
            }
            lrep["fixed_routing_48L"]["Ref_BlockFP8"] = {
                "h_vs_Ref_HighPrec_all": row_metrics(h_ref_q_fix_cat, h_ref_u_cat),
                "h_vs_Ref_HighPrec_pins": {k: row_metrics(h_ref_q_fix_cat[idx], h_ref_u_cat[idx]) for k, idx in pin_flat.items()},
            }
            flips_q_u = _seq_pos_set_flip_stats(
                pre_q_nat["ids_seqs"], ref_u_ids_seqs, ref_u_margin_seqs, pre_q_nat["margin_seqs"], seq_meta
            )
            lrep["natural_routing_48L"]["Ref_BlockFP8"] = {
                "h_vs_Ref_HighPrec_all": row_metrics(h_ref_q_nat_cat, h_ref_u_cat),
                "h_vs_Ref_HighPrec_pins": {k: row_metrics(h_ref_q_nat_cat[idx], h_ref_u_cat[idx]) for k, idx in pin_flat.items()},
                "flips_vs_Ref_HighPrec": flips_q_u,
            }
            if flips_q_u["total_flips"] > 0 and "Ref_BlockFP8_vs_Ref_HighPrec" not in first_flip_summary:
                first_flip_summary["Ref_BlockFP8_vs_Ref_HighPrec"] = {
                    "first_layer": l,
                    "total_flips_at_first_layer": flips_q_u["total_flips"],
                    "samples": flips_q_u["sample_flips"][:4],
                }

        # --- Step B: Run each vLLM backend on Layer l (per-sequence MoE calls so T=141..152 matches TF!) ---
        for bname, vllm_backend, rmode, det in backend_specs:
            moe, re_mod, vllm_cfg, binfo = build_vllm_layer_from_raw(
                w1_raw, w2_raw, w1s_raw, w2s_raw, nw.gate_w, l, vllm_backend, cfg, device,
                reduction_mode=rmode, deterministic=det,
            )
            fe = re_mod.quant_method.moe_kernel.fused_experts
            if l in (0, 23, 47):
                sel_cls = (
                    type(fe._select_experts_impl(ref_x_seqs[0], re_mod.w13_weight, re_mod.w2_weight)).__name__
                    if hasattr(fe, "_select_experts_impl") else type(fe).__name__
                )
                backend_dispatch_audit.setdefault(bname, {})[f"layer_{l}"] = {
                    **binfo,
                    "selected_impl_seq0_T142": sel_cls,
                }

            y_same_seqs: List[torch.Tensor] = []
            y_fix_seqs: List[torch.Tensor] = []
            y_nat_seqs: List[torch.Tensor] = []

            p_fix = pre_vllm_fix[bname]
            p_nat = pre_vllm_nat[bname]

            with set_current_vllm_config(vllm_cfg), set_forward_context(None, vllm_cfg):
                for s_i in range(len(seq_meta)):
                    # 1. Single-layer same-input fixed-routing
                    y_s = re_mod.quant_method.apply(
                        re_mod, ref_x_seqs[s_i], ref_u_wts_seqs[s_i], ref_u_ids_seqs[s_i], None, None
                    )
                    # 2. Full-depth fixed-routing (own hidden state, forced Ref_HighPrec topk_ids & topk_weights)
                    y_f = re_mod.quant_method.apply(
                        re_mod, p_fix["xmoe_seqs"][s_i], ref_u_wts_seqs[s_i], ref_u_ids_seqs[s_i], None, None
                    )
                    # 3. Full-depth natural-routing (own hidden state & own router decisions)
                    y_n = re_mod.quant_method.apply(
                        re_mod, p_nat["xmoe_seqs"][s_i], p_nat["wts_seqs"][s_i], p_nat["ids_seqs"][s_i], None, None
                    )
                    y_same_seqs.append(y_s.clone())
                    y_fix_seqs.append(y_f.clone())
                    y_nat_seqs.append(y_n.clone())
            torch.cuda.synchronize()

            streams_fix[bname] = [
                (r.to(torch.float32) + y.to(torch.float32)).to(torch.bfloat16)
                for r, y in zip(p_fix["res_seqs"], y_fix_seqs)
            ]
            streams_nat[bname] = [
                (r.to(torch.float32) + y.to(torch.float32)).to(torch.bfloat16)
                for r, y in zip(p_nat["res_seqs"], y_nat_seqs)
            ]

            y_same_cat = torch.cat(y_same_seqs, dim=0)
            h_fix_cat = torch.cat(streams_fix[bname], dim=0)
            h_nat_cat = torch.cat(streams_nat[bname], dim=0)

            lrep["same_input_per_layer"][bname] = {
                "vs_Ref_BlockFP8_all": row_metrics(y_same_cat, y_ref_q_cat),
                "vs_Ref_BlockFP8_pins": {k: row_metrics(y_same_cat[idx], y_ref_q_cat[idx]) for k, idx in pin_flat.items()},
                "vs_Ref_HighPrec_all": row_metrics(y_same_cat, y_ref_u_fp64),
                "vs_Ref_HighPrec_pins": {k: row_metrics(y_same_cat[idx], y_ref_u_fp64[idx]) for k, idx in pin_flat.items()},
            }
            lrep["fixed_routing_48L"][bname] = {
                "h_vs_Ref_HighPrec_all": row_metrics(h_fix_cat, h_ref_u_cat),
                "h_vs_Ref_HighPrec_pins": {k: row_metrics(h_fix_cat[idx], h_ref_u_cat[idx]) for k, idx in pin_flat.items()},
                "h_vs_Ref_BlockFP8_all": row_metrics(h_fix_cat, h_ref_q_fix_cat),
                "h_vs_Ref_BlockFP8_pins": {k: row_metrics(h_fix_cat[idx], h_ref_q_fix_cat[idx]) for k, idx in pin_flat.items()},
                "pinned_absmax": {k: float(h_fix_cat[idx].abs().max()) for k, idx in pin_flat.items()},
            }
            flips_vs_u = _seq_pos_set_flip_stats(
                p_nat["ids_seqs"], ref_u_ids_seqs, ref_u_margin_seqs, p_nat["margin_seqs"], seq_meta
            )
            flips_vs_q = _seq_pos_set_flip_stats(
                p_nat["ids_seqs"], ref_q_ids_seqs, ref_q_margin_seqs, p_nat["margin_seqs"], seq_meta
            )
            lrep["natural_routing_48L"][bname] = {
                "h_vs_Ref_HighPrec_all": row_metrics(h_nat_cat, h_ref_u_cat),
                "h_vs_Ref_HighPrec_pins": {k: row_metrics(h_nat_cat[idx], h_ref_u_cat[idx]) for k, idx in pin_flat.items()},
                "h_vs_Ref_BlockFP8_all": row_metrics(h_nat_cat, h_ref_q_nat_cat),
                "h_vs_Ref_BlockFP8_pins": {k: row_metrics(h_nat_cat[idx], h_ref_q_nat_cat[idx]) for k, idx in pin_flat.items()},
                "pinned_absmax": {k: float(h_nat_cat[idx].abs().max()) for k, idx in pin_flat.items()},
                "flips_vs_Ref_HighPrec": flips_vs_u,
                "flips_vs_Ref_BlockFP8": flips_vs_q,
            }
            if flips_vs_u["total_flips"] > 0 and f"{bname}_vs_Ref_HighPrec" not in first_flip_summary:
                first_flip_summary[f"{bname}_vs_Ref_HighPrec"] = {
                    "first_layer": l,
                    "total_flips_at_first_layer": flips_vs_u["total_flips"],
                    "samples": flips_vs_u["sample_flips"][:4],
                }
            if flips_vs_q["total_flips"] > 0 and f"{bname}_vs_Ref_BlockFP8" not in first_flip_summary:
                first_flip_summary[f"{bname}_vs_Ref_BlockFP8"] = {
                    "first_layer": l,
                    "total_flips_at_first_layer": flips_vs_q["total_flips"],
                    "samples": flips_vs_q["sample_flips"][:4],
                }

            del moe, re_mod
            torch.cuda.empty_cache()

        layer_reports.append(lrep)

        # Free layer GPU weights immediately
        del nw, w1_raw, w2_raw, w1s_raw, w2s_raw
        gc.collect()
        torch.cuda.empty_cache()

        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        dt_l = time.time() - tl0
        if l in (0, 1, 2, 3, 5, 11, 23, 35, 47) or l == args.num_layers - 1:
            if args.pass_mode == "e8m0_on":
                c_fix = lrep["fixed_routing_48L"]["C_HyperGEMM_fp32_det"]["h_vs_Ref_HighPrec_pins"]["case1_A_seq0_pred0"]["rel_l2"]
                b_fix = lrep["fixed_routing_48L"]["B_Triton_UE8M0_ON"]["h_vs_Ref_HighPrec_pins"]["case1_A_seq0_pred0"]["rel_l2"]
                a_fix = lrep["fixed_routing_48L"]["A_DeepGEMM_UE8M0_ON"]["h_vs_Ref_HighPrec_pins"]["case1_A_seq0_pred0"]["rel_l2"]
                c_nf = lrep["natural_routing_48L"]["C_HyperGEMM_fp32_det"]["flips_vs_Ref_HighPrec"]["total_flips"]
                b_nf = lrep["natural_routing_48L"]["B_Triton_UE8M0_ON"]["flips_vs_Ref_HighPrec"]["total_flips"]
                a_nf = lrep["natural_routing_48L"]["A_DeepGEMM_UE8M0_ON"]["flips_vs_Ref_HighPrec"]["total_flips"]
                print(f"[L{l:02d}] {dt_l:.1f}s (peakVRAM={peak_gb:.2f}GB) | fix case1 rel_l2 vs U: C={c_fix:.3e} B_on={b_fix:.3e} A_dg={a_fix:.3e} | nat flips(1160): C={c_nf} B_on={b_nf} A_dg={a_nf}", flush=True)
            else:
                b_fix = lrep["fixed_routing_48L"]["B_Triton_UE8M0_OFF"]["h_vs_Ref_HighPrec_pins"]["case1_A_seq0_pred0"]["rel_l2"]
                b_nf = lrep["natural_routing_48L"]["B_Triton_UE8M0_OFF"]["flips_vs_Ref_HighPrec"]["total_flips"]
                print(f"[L{l:02d}] {dt_l:.1f}s (peakVRAM={peak_gb:.2f}GB) | fix case1 rel_l2 vs U: B_off={b_fix:.3e} | nat flips(1160): B_off={b_nf}", flush=True)

    # Per-layer canonical Ref caches already written under ref_layer_dir during Pass 1.
    if args.pass_mode == "e8m0_on":
        print(f"Saved per-layer canonical Ref caches -> {ref_layer_dir}", flush=True)

    # Save final hidden states [backend][mode][seq_idx] -> CPU bf16 tensor for final RMSNorm + lm_head analysis
    final_h_path = os.path.join(args.scratch_dir, f"final_hidden_{args.pass_mode}_L{args.num_layers}.pt")
    final_payload = {
        "pass_mode": args.pass_mode,
        "num_layers": args.num_layers,
        "seq_meta": seq_meta,
        "fixed_routing_48L": {b: [t.cpu() for t in streams_fix[b]] for b in all_backends},
        "natural_routing_48L": {b: [t.cpu() for t in streams_nat[b]] for b in all_backends},
    }
    torch.save(final_payload, final_h_path)

    out_obj = {
        "model": "Qwen/Qwen3-30B-A3B-FP8",
        "revision": "d206ba732169f29bb77fbf80fc2c4b81d4d30782",
        "pass_mode": args.pass_mode,
        "env_VLLM_USE_DEEP_GEMM_E8M0": os.environ["VLLM_USE_DEEP_GEMM_E8M0"],
        "is_deep_gemm_e8m0_used": bool(is_deep_gemm_e8m0_used()),
        "DeepGemmQuantScaleFMT": str(DeepGemmQuantScaleFMT.from_oracle()),
        "num_layers": args.num_layers,
        "total_elapsed_sec": time.time() - t_start,
        "peak_vram_gib": torch.cuda.max_memory_allocated(device) / (1024 ** 3),
        "seq_meta": [{"name": s["name"], "owner": s["owner"], "seq_idx": s["seq_idx"], "prompt_len": s["prompt_len"], "seq_len": len(s["token_ids"])} for s in seq_meta],
        "backend_dispatch_audit": backend_dispatch_audit,
        "first_flip_summary": first_flip_summary,
        "final_hidden_pt": final_h_path,
        "layers": layer_reports,
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    reader.close()
    print(f"DONE [{args.pass_mode}] in {out_obj['total_elapsed_sec']:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
