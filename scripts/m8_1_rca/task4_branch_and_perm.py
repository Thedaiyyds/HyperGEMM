#!/usr/bin/env python3
"""M8.1 Task 4: Code-branch boundary sweep, row-permutation invariance, and routing audit.

Tests csrc/kernels/fused_moe_fp8.cu across all dispatch/routing boundaries for
Qwen3-30B-A3B dims (E=128, top_k=8, H=2048, I=768):
  - Routing switch (T * top_k <= 1024): T = 127, 128, 129
  - pick_bm_moe (floor(T/16)): T = 271/272 (BM 16->32), 527/528 (BM 32->64),
    1039/1040 (BM 64->128 / FC1-B)
  - Controls: T = 1, 16, 37, 580 (total TF token count across 4 seqs)

Checks:
  1. Independent FP64 exact block-FP8 reference (with explicit 1x128 quant,
     128x128 weight scaling, FP64 dot products, SwiGLU, 1x128 re-quant, FC2,
     FP32 top-k weighted reduction) on target rows placed at idx=0, T//2, T-1.
  2. Placement invariance: exact same target row placed at first/middle/last row.
  3. Full row-permutation -> inverse-permutation invariance across all T rows.
  4. Explicit routing metadata audit via do_finalize=False (m_offsets, token_map).
  5. Repeated-run determinism check + Eager vs CUDA Graph check.
  6. Supports both synthetic (with massive-outlier target row simulating pos=0)
     and real Layer-0 checkpoint weights/activations.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import torch
import hypergemm


def fp8_e4m3_quant_1x128_fp64_ref(x_bf16: torch.Tensor, eps: float = 1e-12) -> Tuple[torch.Tensor, torch.Tensor]:
    """Independent 1x128 dynamic FP8 E4M3 quantization matching HyperGEMM contract.

    x_bf16: [R, K] (bfloat16 or float32), K % 128 == 0.
    Returns (q_fp64 [R, K] exact values represented by E4M3, scales_fp32 [R, K//128]).
    """
    R, K = x_bf16.shape
    kb = K // 128
    xf = x_bf16.to(torch.float32).reshape(R, kb, 128)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    denom = torch.clamp(amax, min=eps * 448.0)
    scales = (denom / 448.0).squeeze(-1)  # [R, kb] fp32
    inv_s = torch.where(denom >= 2.0e-36, 448.0 / denom, torch.zeros_like(denom))
    scaled = torch.where(
        inv_s > 0.0,
        xf * inv_s,
        torch.where(denom > 0.0, (xf / denom) * 448.0, torch.zeros_like(xf)),
    )
    scaled = scaled.clamp(-448.0, 448.0)
    q_fp8 = scaled.to(torch.float8_e4m3fn)
    return q_fp8.to(torch.float64).reshape(R, K), scales.to(torch.float32)


def fp64_block_gemm_single_row(
    a_q_fp64: torch.Tensor,   # [K]
    a_s_fp32: torch.Tensor,   # [K//128]
    w_q_fp64: torch.Tensor,   # [N, K]
    w_s_fp32: torch.Tensor,   # [N//128, K//128]
) -> torch.Tensor:
    """Exact blockwise 1x128 x 128x128 dot product in FP64 -> returns [N] fp64."""
    N, K = w_q_fp64.shape
    nb, kb = N // 128, K // 128
    a_blk = a_q_fp64.reshape(kb, 128)                       # [kb, 128]
    w_blk = w_q_fp64.reshape(nb, 128, kb, 128)              # [nb, 128, kb, 128]
    # Per-(nb, kb) block dot product
    # dots: [nb, 128, kb]
    dots = torch.einsum("nmkc,kc->nmk", w_blk, a_blk)
    comb_s = w_s_fp32.to(torch.float64).unsqueeze(1) * a_s_fp32.to(torch.float64).view(1, 1, kb)
    out = (dots * comb_s).sum(dim=-1).reshape(N)
    return out


def fp64_moe_ref_selected_rows(
    x_bf16: torch.Tensor,         # [T, H]
    w1_fp8: torch.Tensor,         # [E, 2I, H] float8_e4m3fn (gate_up)
    w2_fp8: torch.Tensor,         # [E, H, I] float8_e4m3fn
    w1_s: torch.Tensor,           # [E, 2I//128, H//128] fp32
    w2_s: torch.Tensor,           # [E, H//128, I//128] fp32
    topk_ids: torch.Tensor,       # [T, top_k] int32
    topk_weights: torch.Tensor,   # [T, top_k] fp32
    row_indices: List[int],
    eps: float = 1e-12,
    return_stages: bool = False,
) -> Dict[str, Any]:
    """Compute independent FP64 block-FP8 reference ONLY on selected row_indices.

    Also computes unquantized-activation high-precision reference (FP64 dequantized
    weights, no activation FP8 quant) for quantization-noise comparison.
    """
    device = x_bf16.device
    E, two_I, H = w1_fp8.shape
    I = two_I // 2
    sel_x = x_bf16[row_indices]
    a1_q64, a1_s32 = fp8_e4m3_quant_1x128_fp64_ref(sel_x, eps=eps)

    out_quant = torch.zeros((len(row_indices), H), dtype=torch.float32, device=device)
    out_unquant = torch.zeros((len(row_indices), H), dtype=torch.float64, device=device)
    stage_dump = []

    for local_i, r in enumerate(row_indices):
        ids = topk_ids[r].tolist()
        wts = topk_weights[r].to(torch.float32).tolist()
        x_unq_64 = x_bf16[r].to(torch.float64)
        acc_q = torch.zeros(H, dtype=torch.float32, device=device)
        acc_u = torch.zeros(H, dtype=torch.float64, device=device)
        row_stage = {"row": r, "experts": []}
        for k_slot, (e, rw) in enumerate(zip(ids, wts)):
            w1_e = w1_fp8[e].to(torch.float64)
            w1s_e = w1_s[e]
            w2_e = w2_fp8[e].to(torch.float64)
            w2s_e = w2_s[e]

            # --- Quantized-activation exact FP32-scale block-FP8 semantics ---
            fc1_64 = fp64_block_gemm_single_row(a1_q64[local_i], a1_s32[local_i], w1_e, w1s_e)
            g = fc1_64[:I].to(torch.float32)
            u = fc1_64[I:].to(torch.float32)
            sw = (g / (1.0 + torch.exp(-g))) * u
            q1_64, sf1_32 = fp8_e4m3_quant_1x128_fp64_ref(sw.unsqueeze(0), eps=eps)
            fc2_64 = fp64_block_gemm_single_row(q1_64[0], sf1_32[0], w2_e, w2s_e)
            # HyperGEMM fp32_det stores FC2 output in BF16 then reduces in FP32
            fc2_bf16_as_f32 = fc2_64.to(torch.bfloat16).to(torch.float32)
            acc_q = acc_q + fc2_bf16_as_f32 * float(rw)

            # --- Unquantized-activation high-precision ref (exact dequant FP8 weights) ---
            w1_deq = (w1_e.reshape(2 * I // 128, 128, H // 128, 128) * w1s_e.to(torch.float64)[:, None, :, None]).reshape(2 * I, H)
            w2_deq = (w2_e.reshape(H // 128, 128, I // 128, 128) * w2s_e.to(torch.float64)[:, None, :, None]).reshape(H, I)
            fc1_u = w1_deq @ x_unq_64
            gu, uu = fc1_u[:I], fc1_u[I:]
            sw_u = (gu / (1.0 + torch.exp(-gu))) * uu
            fc2_u = w2_deq @ sw_u
            acc_u = acc_u + fc2_u * float(rw)

            if return_stages:
                row_stage["experts"].append({
                    "slot": k_slot,
                    "expert": e,
                    "weight": float(rw),
                    "fc1_max": float(fc1_64.abs().max().item()),
                    "sw_max": float(sw.abs().max().item()),
                    "fc2_max": float(fc2_64.abs().max().item()),
                    "fc2_bf16_vec": fc2_bf16_as_f32.cpu(),
                })
        out_quant[local_i] = acc_q.to(torch.bfloat16).to(torch.float32)
        out_unquant[local_i] = acc_u
        if return_stages:
            stage_dump.append(row_stage)

    return {
        "out_quant_bf16": out_quant.to(torch.bfloat16),
        "out_unquant_fp64": out_unquant,
        "a1_s32": a1_s32,
        "stages": stage_dump,
    }


def row_metrics(cand: torch.Tensor, ref: torch.Tensor) -> Dict[str, Any]:
    c = cand.to(torch.float64)
    r = ref.to(torch.float64)
    diff = c - r
    nonfinite = int((~torch.isfinite(c)).sum().item())
    rn = float(torch.linalg.norm(r).item())
    dn = float(torch.linalg.norm(diff).item())
    rel_l2 = dn / max(rn, 1e-12)
    max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
    cos = float(torch.nn.functional.cosine_similarity(c.reshape(1, -1), r.reshape(1, -1)).item()) if rn > 0 else 1.0
    return {"rel_l2": rel_l2, "max_abs": max_abs, "cos": cos, "nonfinite": nonfinite, "ref_norm": rn}


def audit_routing_metadata(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_s: torch.Tensor,
    w2_s: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> Dict[str, Any]:
    T, top_k = topk_ids.shape
    E = w1.shape[0]
    M_cap = T * top_k
    out_unfin, token_map, m_offsets = hypergemm.fused_moe_fp8(
        x, w1, w2, w1_s, w2_s, topk_ids, topk_weights,
        w1_order="gate_up", do_finalize=False, deterministic=True, reduction_mode="fp32_det",
    )
    torch.cuda.synchronize()
    mo = m_offsets.cpu().tolist()
    tm = token_map.cpu().tolist()
    ids_flat = topk_ids.cpu().reshape(-1).tolist()

    errors = []
    if len(mo) != E + 1:
        errors.append(f"len(m_offsets)={len(mo)} != {E+1}")
    if mo[0] != 0 or mo[-1] != M_cap:
        errors.append(f"m_offsets endpoints ({mo[0]}, {mo[-1]}) != (0, {M_cap})")
    exp_counts = [0] * E
    for e in ids_flat:
        exp_counts[e] += 1
    for e in range(E):
        cnt = mo[e + 1] - mo[e]
        if cnt != exp_counts[e]:
            errors.append(f"expert {e} count {cnt} != expected {exp_counts[e]}")
            break
    if sorted(tm) != list(range(M_cap)):
        errors.append("token_map is not a bijection of 0..M_cap-1")
    else:
        for e in range(E):
            for p in range(mo[e], mo[e + 1]):
                s = tm[p]
                if ids_flat[s] != e:
                    errors.append(f"token_map[{p}]={s} has expert {ids_flat[s]} != {e}")
                    break
            if errors:
                break
    return {
        "T": T,
        "M_cap": M_cap,
        "routing_valid": len(errors) == 0,
        "errors": errors,
        "active_experts": sum(1 for c in exp_counts if c > 0),
        "max_expert_tokens": max(exp_counts),
        "unfinalized_nonfinite": int((~torch.isfinite(out_unfin)).sum().item()),
    }


def make_synthetic_weights(E: int, H: int, I: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(20261223)
    w1_f = torch.randn((E, 2 * I, H), generator=g, device=device, dtype=torch.float32) * 0.04
    w2_f = torch.randn((E, H, I), generator=g, device=device, dtype=torch.float32) * 0.04
    # Blockwise 128x128 quantize to FP8 + exact FP32 scales
    def quant_128x128(w):
        E_, N_, K_ = w.shape
        wb = w.reshape(E_, N_ // 128, 128, K_ // 128, 128)
        am = wb.abs().amax(dim=(2, 4)).clamp(min=1e-12)
        s = (am / 448.0).to(torch.float32)
        q = (wb / s[:, :, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(E_, N_, K_)
        return q.contiguous(), s.contiguous()
    w1_q, w1_s = quant_128x128(w1_f)
    w2_q, w2_s = quant_128x128(w2_f)
    return w1_q, w2_q, w1_s, w2_s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real_layer0"], default="synthetic")
    ap.add_argument("--real-dump", default="docs/experiments/m8_1_rca/layer0_real_inputs.pt")
    ap.add_argument("--out", default="docs/experiments/m8_1_rca/task4_branch_and_perm_synthetic.json")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    E, top_k, H, I = 128, 8, 2048, 768

    if args.mode == "real_layer0":
        blob = torch.load(args.real_dump, map_location=device, weights_only=False)
        w1, w2 = blob["w1_fp8"].to(device), blob["w2_fp8"].to(device)
        w1_s, w2_s = blob["w1_scale"].to(device), blob["w2_scale"].to(device)
        x_target = blob["x_pos0"].to(device=device, dtype=torch.bfloat16).reshape(H)
        ids_target = blob["topk_ids_pos0"].to(device=device, dtype=torch.int32).reshape(top_k)
        wts_target = blob["topk_weights_pos0"].to(device=device, dtype=torch.float32).reshape(top_k)
        x_normal = blob["x_pos2"].to(device=device, dtype=torch.bfloat16).reshape(H)
        ids_normal = blob["topk_ids_pos2"].to(device=device, dtype=torch.int32).reshape(top_k)
        wts_normal = blob["topk_weights_pos2"].to(device=device, dtype=torch.float32).reshape(top_k)
        input_label = "REAL_CHECKPOINT_LAYER0_RECONSTRUCTED"
    else:
        w1, w2, w1_s, w2_s = make_synthetic_weights(E, H, I, device)
        g = torch.Generator(device=device).manual_seed(777)
        # Simulate massive attention-sink outlier at pos=0 alongside normal activations
        x_target = (torch.randn(H, generator=g, device=device, dtype=torch.float32) * 0.8)
        x_target[0] = 640.0
        x_target[129] = -410.0
        x_target[1024] = 1200.0
        x_target = x_target.to(torch.bfloat16)
        ids_target = torch.tensor([0, 7, 19, 43, 64, 91, 112, 127], dtype=torch.int32, device=device)
        wts_target = torch.tensor([0.28, 0.21, 0.14, 0.11, 0.09, 0.07, 0.06, 0.04], dtype=torch.float32, device=device)
        x_normal = (torch.randn(H, generator=g, device=device, dtype=torch.float32) * 0.8).to(torch.bfloat16)
        ids_normal = torch.tensor([2, 11, 25, 38, 55, 77, 100, 120], dtype=torch.int32, device=device)
        wts_normal = torch.tensor([0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04], dtype=torch.float32, device=device)
        input_label = "SYNTHETIC_WITH_OUTLIER_TARGET_ROW"

    # Compute exact single-row FP64 reference for target & normal rows ONCE
    ref_target_dict = fp64_moe_ref_selected_rows(
        x_target.unsqueeze(0), w1, w2, w1_s, w2_s,
        ids_target.unsqueeze(0), wts_target.unsqueeze(0), [0],
    )
    ref_target_q = ref_target_dict["out_quant_bf16"][0]
    ref_target_u = ref_target_dict["out_unquant_fp64"][0]

    ref_normal_dict = fp64_moe_ref_selected_rows(
        x_normal.unsqueeze(0), w1, w2, w1_s, w2_s,
        ids_normal.unsqueeze(0), wts_normal.unsqueeze(0), [0],
    )
    ref_normal_q = ref_normal_dict["out_quant_bf16"][0]
    ref_normal_u = ref_normal_dict["out_unquant_fp64"][0]

    T_list = [1, 16, 37, 127, 128, 129, 271, 272, 527, 528, 580, 1039, 1040]
    results = []
    any_anomaly = False

    for T in T_list:
        g_bg = torch.Generator(device=device).manual_seed(10000 + T)
        x_bg = (torch.randn((T, H), generator=g_bg, device=device, dtype=torch.float32) * 0.7).to(torch.bfloat16)
        # Distinct top-8 experts per background row
        scores = torch.randn((T, E), generator=g_bg, device=device, dtype=torch.float32)
        top_vals, top_idx = torch.topk(scores, k=top_k, dim=-1)
        wts_bg = torch.softmax(top_vals, dim=-1).to(torch.float32)
        ids_bg = top_idx.to(torch.int32)

        expected_route = "small_fused" if (T * top_k <= 1024) else "general_multi_cta"
        avg_m = (T * top_k) // E
        expected_bm = 16 if avg_m <= 16 else (32 if avg_m <= 32 else (64 if avg_m <= 64 else 128))

        placements = sorted({0, T // 2, T - 1})
        placement_outs = {}
        placement_metrics = {}
        for pos in placements:
            x = x_bg.clone()
            ids = ids_bg.clone()
            wts = wts_bg.clone()
            x[pos] = x_target
            ids[pos] = ids_target
            wts[pos] = wts_target
            if T >= 3:
                ctrl_pos = (pos + 1) % T
                x[ctrl_pos] = x_normal
                ids[ctrl_pos] = ids_normal
                wts[ctrl_pos] = wts_normal

            y1 = hypergemm.fused_moe_fp8(
                x, w1, w2, w1_s, w2_s, ids, wts,
                w1_order="gate_up", do_finalize=True, deterministic=True, reduction_mode="fp32_det",
            )
            y2 = hypergemm.fused_moe_fp8(
                x, w1, w2, w1_s, w2_s, ids, wts,
                w1_order="gate_up", do_finalize=True, deterministic=True, reduction_mode="fp32_det",
            )
            torch.cuda.synchronize()
            det_bit_eq = bool(torch.equal(y1, y2))
            m_q = row_metrics(y1[pos], ref_target_q)
            m_u = row_metrics(y1[pos], ref_target_u)
            m_ctrl = row_metrics(y1[(pos + 1) % T], ref_normal_q) if T >= 3 else None

            placement_outs[pos] = y1[pos].clone()
            placement_metrics[str(pos)] = {
                "vs_fp64_quant_ref": m_q,
                "vs_fp64_unquant_ref": m_u,
                "ctrl_normal_vs_fp64_quant_ref": m_ctrl,
                "repeat_bitwise_equal": det_bit_eq,
            }
            if m_q["rel_l2"] > 1e-2 or m_q["nonfinite"] > 0 or not det_bit_eq:
                any_anomaly = True

        # Cross-placement invariance (first vs middle vs last row)
        base_vec = placement_outs[0]
        cross_place = {}
        for pos in placements:
            cross_place[f"0_vs_{pos}"] = {
                "bitwise_equal": bool(torch.equal(base_vec, placement_outs[pos])),
                "max_abs": float((base_vec.float() - placement_outs[pos].float()).abs().max().item()),
                "rel_l2": row_metrics(placement_outs[pos], base_vec)["rel_l2"],
            }

        # Full row-permutation -> inverse-permutation invariance (with target at 0)
        x_base = x_bg.clone()
        ids_base = ids_bg.clone()
        wts_base = wts_bg.clone()
        x_base[0] = x_target
        ids_base[0] = ids_target
        wts_base[0] = wts_target
        y_base = hypergemm.fused_moe_fp8(
            x_base, w1, w2, w1_s, w2_s, ids_base, wts_base,
            w1_order="gate_up", do_finalize=True, deterministic=True, reduction_mode="fp32_det",
        )
        perm = torch.randperm(T, generator=g_bg, device=device)
        inv_perm = torch.argsort(perm)
        y_perm = hypergemm.fused_moe_fp8(
            x_base[perm].contiguous(), w1, w2, w1_s, w2_s,
            ids_base[perm].contiguous(), wts_base[perm].contiguous(),
            w1_order="gate_up", do_finalize=True, deterministic=True, reduction_mode="fp32_det",
        )
        torch.cuda.synchronize()
        y_unperm = y_perm[inv_perm]
        perm_all = row_metrics(y_unperm, y_base)
        perm_bit_eq = bool(torch.equal(y_unperm, y_base))
        perm_target = row_metrics(y_unperm[0], y_base[0])
        if perm_all["rel_l2"] > 1e-2 or perm_all["nonfinite"] > 0:
            any_anomaly = True

        # Routing metadata audit via do_finalize=False
        route_audit = audit_routing_metadata(x_base, w1, w2, w1_s, w2_s, ids_base, wts_base)
        if not route_audit["routing_valid"]:
            any_anomaly = True

        # CUDA Graph check on key boundaries (16, 129, 272, 528, 580, 1040) or any anomaly
        cg_check = None
        if T in (1, 16, 128, 129, 272, 528, 580, 1040) or any_anomaly:
            ws_bytes = hypergemm.moe_workspace_bytes(T, E, top_k, H, I, False, False)
            ws = torch.empty(ws_bytes, dtype=torch.uint8, device=device)
            out_cg = torch.empty((T, H), dtype=torch.bfloat16, device=device)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    hypergemm.fused_moe_fp8(
                        x_base, w1, w2, w1_s, w2_s, ids_base, wts_base,
                        w1_order="gate_up", do_finalize=True, deterministic=True,
                        reduction_mode="fp32_det", workspace=ws, out=out_cg,
                    )
            torch.cuda.current_stream().wait_stream(s)
            g_cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_cg):
                hypergemm.fused_moe_fp8(
                    x_base, w1, w2, w1_s, w2_s, ids_base, wts_base,
                    w1_order="gate_up", do_finalize=True, deterministic=True,
                    reduction_mode="fp32_det", workspace=ws, out=out_cg,
                )
            out_cg.zero_()
            g_cg.replay()
            torch.cuda.synchronize()
            cg_check = {
                "bitwise_equal_to_eager": bool(torch.equal(out_cg, y_base)),
                "all_rows_metrics": row_metrics(out_cg, y_base),
                "target_row_metrics": row_metrics(out_cg[0], y_base[0]),
            }

        entry = {
            "T": T,
            "expected_route_branch": expected_route,
            "avg_m_floor": avg_m,
            "expected_bm": expected_bm,
            "placements": placement_metrics,
            "cross_placement_invariance": cross_place,
            "full_row_permutation_invariance": {
                "bitwise_equal": perm_bit_eq,
                "all_rows": perm_all,
                "target_row": perm_target,
            },
            "routing_audit": route_audit,
            "cudagraph_check": cg_check,
        }
        results.append(entry)

        p0_q = placement_metrics["0"]["vs_fp64_quant_ref"]
        p_mid_q = placement_metrics[str(T // 2)]["vs_fp64_quant_ref"]
        p_last_q = placement_metrics[str(T - 1)]["vs_fp64_quant_ref"]
        cp_max = max(v["max_abs"] for v in cross_place.values())
        cg_s = f"CG_eq={cg_check['bitwise_equal_to_eager']}" if cg_check else "CG=-"
        print(
            f"T={T:4d} ({expected_route:17s} BM={expected_bm:3d}) | "
            f"rel_l2[0/mid/last]={p0_q['rel_l2']:.2e}/{p_mid_q['rel_l2']:.2e}/{p_last_q['rel_l2']:.2e} | "
            f"max_abs[0]={p0_q['max_abs']:.2e} | place_diff={cp_max:.2e} | "
            f"perm_eq={perm_bit_eq} (max={perm_all['max_abs']:.2e}) | "
            f"route_ok={route_audit['routing_valid']} | {cg_s}"
        )

    out_obj = {
        "mode": args.mode,
        "input_label": input_label,
        "dims": {"E": E, "top_k": top_k, "H": H, "I": I},
        "target_row_quant_vs_unquant_ref": row_metrics(ref_target_q, ref_target_u),
        "normal_row_quant_vs_unquant_ref": row_metrics(ref_normal_q, ref_normal_u),
        "any_anomaly_detected": any_anomaly,
        "sweep": results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\nSaved -> {args.out} | any_anomaly={any_anomaly}")


if __name__ == "__main__":
    main()
