"""Exact reference implementations for HyperGEMM correctness tests (Spec §4)."""
from typing import Dict, Tuple
import torch
import torch.nn.functional as F

FP8_MAX = 448.0


def quant_fp8_1x128(x: torch.Tensor, eps: float = 1e-12) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-(1, 128) dynamic FP8 E4M3FN quantization matching Spec §4.1 (reciprocal multiply)."""
    assert x.dim() == 2 and x.size(1) % 128 == 0
    M, K = x.shape
    kb = K // 128
    xf = x.float().view(M, kb, 128)
    amax = xf.abs().amax(dim=-1)
    denom = amax.clamp(min=eps * FP8_MAX)
    # Use tensor-tensor division for exact IEEE-754 div.rn.f32 (matches FP64->FP32 and nvcc
    # without --use_fast_math; PyTorch scalar `448.0 / denom` / `denom / 448.0` can be 1 ULP off).
    c448 = torch.tensor(FP8_MAX, device=x.device, dtype=torch.float32)
    scale = (denom / c448).contiguous()
    # Guard denom == 0 (a_scale_eps == 0 on all-zero blocks) and subnormal denom where 448/denom overflows.
    safe_denom = denom.clamp(min=1e-45)
    inv_s = torch.where(denom >= 2.0e-36, c448 / safe_denom, torch.zeros_like(denom))
    scaled = torch.where(
        (inv_s > 0).unsqueeze(-1),
        xf * inv_s.unsqueeze(-1),
        torch.where((denom > 0).unsqueeze(-1), (xf / safe_denom.unsqueeze(-1)) * c448, torch.zeros_like(xf)),
    )
    q = scaled.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(M, K).contiguous()
    return q, scale


def quant_fp8_128x128(w: torch.Tensor, eps: float = 1e-12) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-(128, 128) block FP8 E4M3FN quantization. Supports [N, K] or [E, N, K]."""
    assert w.dim() in (2, 3) and w.size(-1) % 128 == 0 and w.size(-2) % 128 == 0
    squeezed = w.dim() == 2
    if squeezed:
        w = w.unsqueeze(0)
    E, N, K = w.shape
    nb, kb = N // 128, K // 128
    wf = w.float().view(E, nb, 128, kb, 128)
    denom = wf.abs().amax(dim=(2, 4)).clamp(min=eps * FP8_MAX)
    scale = (denom / FP8_MAX).contiguous()
    inv_s = FP8_MAX / denom
    q = (wf * inv_s[:, :, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(E, N, K).contiguous()
    if squeezed:
        return q.squeeze(0), scale.squeeze(0)
    return q, scale


def _norm_a_scale_mk(a_scale: torch.Tensor, M: int, kb: int, a_layout: str) -> torch.Tensor:
    if a_scale.shape == (M, kb) and a_scale.shape == (kb, M):
        if a_layout == "KM":
            return a_scale.t()
        return a_scale
    if a_scale.shape == (kb, M):
        return a_scale.t()
    return a_scale


def ref_fp8_gemm_fp64(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    a_layout: str = "auto",
    b_layout: str = "NK",
) -> torch.Tensor:
    """Exact FP64 reference per-128-K block dot product for D = A @ B^T."""
    M, K = a.shape
    N = b.shape[0]
    if M == 0:
        return torch.empty((0, N), device=a.device, dtype=torch.float64)
    kb, nb = K // 128, N // 128
    sa = _norm_a_scale_mk(a_scale, M, kb, a_layout).to(torch.float64)
    sb = (b_scale.t() if b_layout in ("KN", "MN") else b_scale).to(torch.float64)
    af = a.to(torch.float64).view(M, kb, 128)
    bf = b.to(torch.float64).view(N, kb, 128)
    out = torch.zeros((M, N), device=a.device, dtype=torch.float64)
    for bi in range(kb):
        dot = af[:, bi, :] @ bf[:, bi, :].t()
        sb_exp = sb[:, bi].repeat_interleave(128).unsqueeze(0)
        out += dot * (sa[:, bi : bi + 1] * sb_exp)
    return out


def ref_fused_moe_fp32(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    a1_scale: torch.Tensor = None,
    a1_layout: str = "auto",
    w1_order: str = "gate_up",
    w_scale_layout: str = "NK",
    a_scale_eps: float = 1e-12,
    apply_router_weight_on_input: bool = False,
    local_expert_offset: int = 0,
    bf16_seq_reduce: bool = False,
) -> torch.Tensor:
    """Exact same-quant-semantics FP32 (or BF16 sequential) reference for Fused MoE."""
    T, H = hidden_states.shape
    E_local, _, _ = w1.shape
    I = w2.shape[2]
    top_k = topk_ids.shape[1]
    if apply_router_weight_on_input:
        assert top_k == 1

    if hidden_states.dtype == torch.float8_e4m3fn:
        assert a1_scale is not None
        aq = hidden_states
        sa = _norm_a_scale_mk(a1_scale, T, H // 128, a1_layout).float()
        if apply_router_weight_on_input:
            sa = sa * topk_weights[:, 0:1].float()
    else:
        xin = hidden_states.float()
        if apply_router_weight_on_input:
            xin = xin * topk_weights[:, 0:1].float()
        aq, sa = quant_fp8_1x128(xin, eps=a_scale_eps)

    out = torch.zeros((T, H), device=hidden_states.device, dtype=torch.bfloat16 if bf16_seq_reduce else torch.float32)
    for t in range(T):
        for j in range(top_k):
            e_glob = int(topk_ids[t, j].item())
            e = e_glob - local_expert_offset
            if e < 0 or e >= E_local:
                continue
            y1 = ref_fp8_gemm_fp64(aq[t : t + 1], w1[e], sa[t : t + 1], w1_scale[e], "MK", w_scale_layout).float()
            if w1_order == "gate_up":
                gate, up = y1[:, :I], y1[:, I:]
            else:
                up, gate = y1[:, :I], y1[:, I:]
            act = F.silu(gate) * up
            q1, s1 = quant_fp8_1x128(act, eps=a_scale_eps)
            y2 = ref_fp8_gemm_fp64(q1, w2[e], s1, w2_scale[e], "MK", w_scale_layout).float()
            if not apply_router_weight_on_input:
                y2 = y2 * topk_weights[t, j].float()
            if bf16_seq_reduce:
                out[t] = (out[t].bfloat16() + y2.squeeze(0).bfloat16()).bfloat16()
            else:
                out[t] += y2.squeeze(0)
    return out


def check_metrics(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    rel_l2_max: float = None,
    cos_min: float = None,
    allow_nan: bool = False,
) -> Dict[str, float]:
    g = got.detach().to(torch.float64).reshape(-1)
    r = ref.detach().to(torch.float64).reshape(-1)
    if not allow_nan:
        assert not torch.isnan(g).any(), "Unexpected NaN in output"
        assert not torch.isinf(g).any(), "Unexpected Inf in output"
    diff = g - r
    l2_err = torch.linalg.vector_norm(diff).item()
    l2_ref = torch.linalg.vector_norm(r).item()
    l2_g = torch.linalg.vector_norm(g).item()
    rel_l2 = (l2_err / l2_ref) if l2_ref > 0.0 else (0.0 if l2_err == 0.0 else float("inf"))
    if l2_g > 0.0 and l2_ref > 0.0:
        # Scale-invariant cosine similarity in FP64 (avoids l2_g * l2_ref underflow/overflow).
        cos = torch.dot(g / l2_g, r / l2_ref).item()
    elif l2_g == 0.0 and l2_ref == 0.0:
        cos = 1.0
    else:
        cos = 0.0
    max_abs = diff.abs().max().item() if diff.numel() > 0 else 0.0
    if rel_l2_max is not None:
        assert rel_l2 <= rel_l2_max, f"rel_l2={rel_l2:.3e} > {rel_l2_max:.3e} (max_abs={max_abs:.3e})"
    if cos_min is not None:
        assert cos >= cos_min, f"cos_sim={cos:.6f} < {cos_min:.6f}"
    return {"rel_l2": rel_l2, "cos_sim": cos, "max_abs": max_abs}
