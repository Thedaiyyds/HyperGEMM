"""Python wrappers and fake/meta kernels for HyperGEMM torch.ops.hypergemm operators."""
from typing import Dict, Optional, Tuple, Union
import torch


@torch.library.register_fake("hypergemm::fp8_gemm_nt")
def _fp8_gemm_nt_fake(a, b, a_scale, b_scale, a_scale_layout="auto", b_scale_layout="NK",
                      out_dtype=None, variant_override=-1):
    dt = out_dtype if out_dtype is not None else torch.bfloat16
    torch._check(a.dim() == 2 and b.dim() == 2, lambda: "a and b must be 2D")
    torch._check(a.size(1) == b.size(1), lambda: "K mismatch")
    torch._check(b.size(0) % 128 == 0 and a.size(1) % 128 == 0, lambda: "N,K % 128 != 0")
    return torch.empty((a.size(0), b.size(0)), device=a.device, dtype=dt)


@torch.library.register_fake("hypergemm::fp8_gemm_nt_out")
def _fp8_gemm_nt_out_fake(a, b, a_scale, b_scale, out, a_scale_layout="auto",
                          b_scale_layout="NK", variant_override=-1):
    torch._check(out.shape == (a.size(0), b.size(0)), lambda: "out shape mismatch")
    return out


@torch.library.register_fake("hypergemm::fp8_grouped_gemm_nt_contiguous")
def _fp8_gg_contig_fake(a, b, a_scale, b_scale, m_offsets, a_scale_layout="auto",
                        b_scale_layout="NK", out_dtype=None, workspace=None, tile_policy="auto"):
    dt = out_dtype if out_dtype is not None else torch.bfloat16
    torch._check(a.dim() == 2 and b.dim() == 3, lambda: "a must be 2D, b must be 3D")
    torch._check(b.size(1) % 128 == 0 and a.size(1) % 128 == 0, lambda: "N,K % 128 != 0")
    return torch.empty((a.size(0), b.size(1)), device=a.device, dtype=dt)


@torch.library.register_fake("hypergemm::fp8_grouped_gemm_nt_contiguous_out")
def _fp8_gg_contig_out_fake(a, b, a_scale, b_scale, m_offsets, out, a_scale_layout="auto",
                            b_scale_layout="NK", workspace=None, tile_policy="auto"):
    torch._check(out.shape == (a.size(0), b.size(1)), lambda: "out shape mismatch")
    return out


@torch.library.register_fake("hypergemm::fp8_grouped_gemm_nt_masked")
def _fp8_gg_masked_fake(a, b, a_scale, b_scale, masked_m, a_scale_layout="auto",
                        b_scale_layout="NK", out_dtype=None):
    dt = out_dtype if out_dtype is not None else torch.bfloat16
    torch._check(a.dim() == 3 and b.dim() == 3, lambda: "a and b must be 3D")
    torch._check(b.size(1) % 128 == 0 and a.size(2) % 128 == 0, lambda: "N,K % 128 != 0")
    return torch.empty((a.size(0), a.size(1), b.size(1)), device=a.device, dtype=dt)


@torch.library.register_fake("hypergemm::fp8_grouped_gemm_nt_masked_out")
def _fp8_gg_masked_out_fake(a, b, a_scale, b_scale, masked_m, out, a_scale_layout="auto",
                            b_scale_layout="NK"):
    torch._check(out.shape == (a.size(0), a.size(1), b.size(1)), lambda: "out shape mismatch")
    return out


@torch.library.register_fake("hypergemm::fused_moe_fp8")
def _fused_moe_fake(hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights,
                    a1_scale=None, a1_scale_layout="auto", w_scale_layout="NK", w1_order="gate_up",
                    a_scale_eps=1e-12, apply_router_weight_on_input=False, local_expert_offset=0,
                    deterministic=True, reduction_mode="auto", tile_policy="auto", workspace=None):
    torch._check(hidden_states.dim() == 2 and w1.dim() == 3 and w2.dim() == 3,
                 lambda: "invalid dims for fused_moe_fp8")
    torch._check(topk_ids.dim() == 2 and topk_weights.dim() == 2,
                 lambda: "topk_ids and topk_weights must be 2D")
    torch._check(hidden_states.size(1) % 128 == 0 and w1.size(1) % 256 == 0,
                 lambda: "H and I must be multiples of 128")
    return torch.empty((hidden_states.size(0), hidden_states.size(1)),
                       device=hidden_states.device, dtype=torch.bfloat16)


@torch.library.register_fake("hypergemm::fused_moe_fp8_out")
def _fused_moe_out_fake(hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights, out,
                        a1_scale=None, a1_scale_layout="auto", w_scale_layout="NK",
                        w1_order="gate_up", a_scale_eps=1e-12, apply_router_weight_on_input=False,
                        local_expert_offset=0, deterministic=True, reduction_mode="auto",
                        tile_policy="auto", workspace=None):
    torch._check(out.shape == (hidden_states.size(0), hidden_states.size(1)),
                 lambda: "out shape mismatch")
    return out


@torch.library.register_fake("hypergemm::fused_moe_fp8_unfinalized")
def _fused_moe_unfin_fake(hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights,
                          a1_scale=None, a1_scale_layout="auto", w_scale_layout="NK",
                          w1_order="gate_up", a_scale_eps=1e-12, apply_router_weight_on_input=False,
                          local_expert_offset=0, tile_policy="auto", workspace=None):
    torch._check(hidden_states.dim() == 2 and w1.dim() == 3 and topk_ids.dim() == 2,
                 lambda: "invalid dims for fused_moe_fp8_unfinalized")
    m_cap = hidden_states.size(0) * topk_ids.size(1)
    dev = hidden_states.device
    return (
        torch.empty((m_cap, hidden_states.size(1)), device=dev, dtype=torch.bfloat16),
        torch.empty((m_cap,), device=dev, dtype=torch.int32),
        torch.empty((w1.size(0) + 1,), device=dev, dtype=torch.int32),
    )


@torch.library.register_fake("hypergemm::fused_moe_fp8_unfinalized_out")
def _fused_moe_unfin_out_fake(hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights,
                              out_fc2, out_token_map, out_m_offsets, a1_scale=None,
                              a1_scale_layout="auto", w_scale_layout="NK", w1_order="gate_up",
                              a_scale_eps=1e-12, apply_router_weight_on_input=False,
                              local_expert_offset=0, tile_policy="auto", workspace=None):
    m_cap = hidden_states.size(0) * topk_ids.size(1)
    torch._check(out_fc2.shape == (m_cap, hidden_states.size(1)), lambda: "out_fc2 shape mismatch")
    torch._check(out_token_map.shape == (m_cap,), lambda: "out_token_map shape mismatch")
    torch._check(out_m_offsets.shape == (w1.size(0) + 1,), lambda: "out_m_offsets shape mismatch")
    return out_fc2, out_token_map, out_m_offsets


def device_info(device: int = -1) -> Dict[str, int]:
    vals = torch.ops.hypergemm.device_info(device)
    return {
        "device_id": int(vals[0]),
        "cc_major": int(vals[1]),
        "cc_minor": int(vals[2]),
        "sm_count": int(vals[3]),
        "l2_bytes": int(vals[4]),
        "smem_per_block_optin": int(vals[5]),
    }


def grouped_gemm_workspace_bytes(E: int, M_cap: int, N: int, K: int) -> int:
    return int(torch.ops.hypergemm.grouped_gemm_workspace_bytes(E, M_cap, N, K))


def moe_workspace_bytes(
    T: int,
    E_local: int,
    top_k: int,
    H: int,
    I: int,
    need_fp32_scratch: bool = False,
    prequant_input: bool = False,
) -> int:
    return int(
        torch.ops.hypergemm.moe_workspace_bytes(
            T, E_local, top_k, H, I, need_fp32_scratch, prequant_input
        )
    )


def fp8_gemm_nt(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    a_scale_layout: str = "auto",
    b_scale_layout: str = "NK",
    out_dtype: Optional[torch.dtype] = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is not None:
        if out_dtype is not None and out.dtype != out_dtype:
            raise RuntimeError(f"out.dtype ({out.dtype}) != out_dtype ({out_dtype})")
        return torch.ops.hypergemm.fp8_gemm_nt_out(
            a, b, a_scale, b_scale, out, a_scale_layout, b_scale_layout, -1
        )
    return torch.ops.hypergemm.fp8_gemm_nt(
        a, b, a_scale, b_scale, a_scale_layout, b_scale_layout, out_dtype, -1
    )


def fp8_grouped_gemm_nt_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_offsets: torch.Tensor,
    *,
    a_scale_layout: str = "auto",
    b_scale_layout: str = "NK",
    out_dtype: Optional[torch.dtype] = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    tile_policy: str = "auto",
) -> torch.Tensor:
    if out is not None:
        if out_dtype is not None and out.dtype != out_dtype:
            raise RuntimeError(f"out.dtype ({out.dtype}) != out_dtype ({out_dtype})")
        return torch.ops.hypergemm.fp8_grouped_gemm_nt_contiguous_out(
            a, b, a_scale, b_scale, m_offsets, out, a_scale_layout, b_scale_layout,
            workspace, tile_policy,
        )
    return torch.ops.hypergemm.fp8_grouped_gemm_nt_contiguous(
        a, b, a_scale, b_scale, m_offsets, a_scale_layout, b_scale_layout,
        out_dtype, workspace, tile_policy,
    )


def fp8_grouped_gemm_nt_masked(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    masked_m: torch.Tensor,
    *,
    a_scale_layout: str = "auto",
    b_scale_layout: str = "NK",
    out_dtype: Optional[torch.dtype] = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is not None:
        if out_dtype is not None and out.dtype != out_dtype:
            raise RuntimeError(f"out.dtype ({out.dtype}) != out_dtype ({out_dtype})")
        return torch.ops.hypergemm.fp8_grouped_gemm_nt_masked_out(
            a, b, a_scale, b_scale, masked_m, out, a_scale_layout, b_scale_layout,
        )
    return torch.ops.hypergemm.fp8_grouped_gemm_nt_masked(
        a, b, a_scale, b_scale, masked_m, a_scale_layout, b_scale_layout, out_dtype,
    )


def fused_moe_fp8(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    a1_scale: Optional[torch.Tensor] = None,
    a1_scale_layout: str = "auto",
    w_scale_layout: str = "NK",
    w1_order: str = "gate_up",
    a_scale_eps: float = 1e-12,
    apply_router_weight_on_input: bool = False,
    local_expert_offset: int = 0,
    do_finalize: bool = True,
    deterministic: bool = True,
    reduction_mode: str = "auto",
    tile_policy: str = "auto",
    workspace: Optional[torch.Tensor] = None,
    out: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    if do_finalize:
        if out is not None:
            return torch.ops.hypergemm.fused_moe_fp8_out(
                hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights, out,
                a1_scale, a1_scale_layout, w_scale_layout, w1_order, a_scale_eps,
                apply_router_weight_on_input, local_expert_offset, deterministic,
                reduction_mode, tile_policy, workspace,
            )
        return torch.ops.hypergemm.fused_moe_fp8(
            hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights,
            a1_scale, a1_scale_layout, w_scale_layout, w1_order, a_scale_eps,
            apply_router_weight_on_input, local_expert_offset, deterministic,
            reduction_mode, tile_policy, workspace,
        )
    if reduction_mode not in ("auto", "fp32_det", "fp32_atomic", "bf16_atomic"):
        raise ValueError(f"Unsupported reduction_mode: {reduction_mode!r}")
    if out is not None:
        if not (isinstance(out, (tuple, list)) and len(out) == 3):
            raise TypeError("When do_finalize=False, `out` must be a 3-tuple (fc2_out, token_map, m_offsets).")
        fc2, tmap, moff = out
        return torch.ops.hypergemm.fused_moe_fp8_unfinalized_out(
            hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights, fc2, tmap, moff,
            a1_scale, a1_scale_layout, w_scale_layout, w1_order, a_scale_eps,
            apply_router_weight_on_input, local_expert_offset, tile_policy, workspace,
        )
    return torch.ops.hypergemm.fused_moe_fp8_unfinalized(
        hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights,
        a1_scale, a1_scale_layout, w_scale_layout, w1_order, a_scale_eps,
        apply_router_weight_on_input, local_expert_offset, tile_policy, workspace,
    )


def fp8_gemm_nt_legacy_ref(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    a_scale_layout: str = "auto",
    b_scale_layout: str = "NK",
) -> torch.Tensor:
    return torch.ops.hypergemm.fp8_gemm_nt_legacy_ref(
        a, b, a_scale, b_scale, a_scale_layout, b_scale_layout
    )
