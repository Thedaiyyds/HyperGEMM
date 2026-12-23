"""Real vLLM 0.35.0 local integration verification across Groups A / B / C (M6.1).

Supports BOTH:
  - Small real vLLM MoE layer (`--shape small`: E=8, top_k=2, H=512, I=256)
  - Real Qwen3-30B-A3B-FP8 single-layer dimensions (`--shape qwen3_30b`: E=128, top_k=8, H=2048, I=768)

Supports running in EITHER:
  - Completely UNPATCHED native vLLM (`--group A_auto`, works even when `hypergemm` is not installed)
  - Patched vLLM + non-editable `hypergemm` wheel (`--group all` or individual `A_auto`/`B_triton`/`C_hypergemm`/`C_bf16_atomic`)

Key M6.1 verification properties:
  - Records exact package versions, Python/package/`_C` paths, patch presence, Oracle-selected
    `fp8_backend`, `experts_cls`, `fused_experts` instance class, and `is_deep_gemm_e8m0_used`.
  - Evaluates parity against BOTH exact FP32-scale FP64 Block-FP8 ref AND unquantized BF16 ref.
  - Wraps ONLY the post-warmup real forward call in `cudaProfilerStart/Stop` when `--profile-request`
    is set, so `nsys --capture-range=cudaProfilerApi` proves which actual GPU kernels run for
    a real request (separate from warmup / CUDA Graph capture, and proving hybrid backend branch!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

try:
    import hypergemm
    from hypergemm.adapters.vllm import HyperGemmFusedMoEExperts
    _HAS_HYPERGEMM = True
except ImportError:
    hypergemm = None  # type: ignore[assignment]
    HyperGemmFusedMoEExperts = None  # type: ignore[assignment]
    _HAS_HYPERGEMM = False


SHAPES = {
    "small": {"E": 8, "top_k": 2, "H": 512, "I": 256, "T_eager": 37, "T_cg": 16},
    "qwen3_30b": {"E": 128, "top_k": 8, "H": 2048, "I": 768, "T_eager": 37, "T_cg": 16},
}


def _quant_fp8_128x128(w: torch.Tensor, eps: float = 1e-12):
    E, N, K = w.shape
    nb, kb = N // 128, K // 128
    wf = w.float().view(E, nb, 128, kb, 128)
    denom = wf.abs().amax(dim=(2, 4)).clamp(min=eps * 448.0)
    scale = (denom / 448.0).contiguous()
    q = (wf * (448.0 / denom)[:, :, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(E, N, K).contiguous(), scale


def _quant_1x128_ieee(x: torch.Tensor, eps: float = 1e-12):
    M, K = x.shape
    kb = K // 128
    xf = x.float().view(M, kb, 128)
    denom = xf.abs().amax(dim=-1).clamp(min=eps * 448.0)
    c448 = torch.tensor(448.0, device=x.device, dtype=torch.float32)
    scale = (denom / c448).contiguous()
    inv_s = c448 / denom
    q = (xf * inv_s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(M, K).contiguous()
    return q, scale


def _ref_block_gemm_fp64(a_q, b_q, a_s, b_s):
    M, K = a_q.shape
    N = b_q.shape[0]
    kb = K // 128
    af = a_q.to(torch.float64).view(M, kb, 128)
    bf = b_q.to(torch.float64).view(N, kb, 128)
    sa = a_s.to(torch.float64)
    sb = b_s.to(torch.float64)
    out = torch.zeros((M, N), device=a_q.device, dtype=torch.float64)
    for bi in range(kb):
        dot = af[:, bi, :] @ bf[:, bi, :].t()
        out += dot * (sa[:, bi : bi + 1] * sb[:, bi].repeat_interleave(128).unsqueeze(0))
    return out.float()


def _ref_vllm_fp8_moe_fp32(
    x: torch.Tensor,
    router_logits: torch.Tensor,
    w13_q: torch.Tensor,
    w2_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_s: torch.Tensor,
    top_k: int,
    renormalize: bool = True,
) -> torch.Tensor:
    """Exact FP64-GEMM reference matching vLLM softmax top-k + Block FP8 [gate, up] SwiGLU."""
    T, H = x.shape
    I = w13_q.shape[1] // 2
    probs = torch.softmax(router_logits.float(), dim=-1)
    topk_w, topk_ids = torch.topk(probs, k=top_k, dim=-1)
    if renormalize:
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

    qx, sx = _quant_1x128_ieee(x)
    out = torch.zeros((T, H), device=x.device, dtype=torch.float32)
    for t in range(T):
        for j in range(top_k):
            e = int(topk_ids[t, j].item())
            y1 = _ref_block_gemm_fp64(qx[t : t + 1], w13_q[e], sx[t : t + 1], w13_s[e])
            gate, up = y1[:, :I], y1[:, I:]
            act = F.silu(gate) * up
            qa, sa = _quant_1x128_ieee(act)
            y2 = _ref_block_gemm_fp64(qa, w2_q[e], sa, w2_s[e])
            out[t] += y2.squeeze(0) * topk_w[t, j]
    return out


def _ref_vllm_unquant_bf16(
    x: torch.Tensor,
    router_logits: torch.Tensor,
    w13_bf16_cpu: torch.Tensor,
    w2_bf16_cpu: torch.Tensor,
    top_k: int,
    renormalize: bool = True,
) -> torch.Tensor:
    T, H = x.shape
    I = w13_bf16_cpu.shape[1] // 2
    probs = torch.softmax(router_logits.float(), dim=-1)
    topk_w, topk_ids = torch.topk(probs, k=top_k, dim=-1)
    if renormalize:
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
    used = sorted(topk_ids.unique().cpu().tolist())
    w1_map = {e: w13_bf16_cpu[e].cuda().float() for e in used}
    w2_map = {e: w2_bf16_cpu[e].cuda().float() for e in used}
    xf = x.float()
    out = torch.zeros((T, H), device=x.device, dtype=torch.float32)
    for t in range(T):
        for j in range(top_k):
            e = int(topk_ids[t, j].item())
            y1 = xf[t : t + 1] @ w1_map[e].t()
            gate, up = y1[:, :I], y1[:, I:]
            y2 = (F.silu(gate) * up) @ w2_map[e].t()
            out[t] += y2.squeeze(0) * topk_w[t, j]
    del w1_map, w2_map
    return out


def _metrics(got: torch.Tensor, ref: torch.Tensor):
    g = got.detach().to(torch.float64).reshape(-1)
    r = ref.detach().to(torch.float64).reshape(-1)
    assert not torch.isnan(g).any() and not torch.isinf(g).any(), "NaN/Inf in output!"
    l2_e = torch.linalg.vector_norm(g - r).item()
    l2_r = torch.linalg.vector_norm(r).item()
    l2_g = torch.linalg.vector_norm(g).item()
    rel_l2 = l2_e / max(l2_r, 1e-300)
    cos = torch.dot(g / l2_g, r / l2_r).item()
    return rel_l2, cos


def verify_cli_and_oracle_if_patched() -> Dict[str, Any]:
    from vllm.config.kernel import KernelConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        Fp8MoeBackend,
        backend_to_kernel_cls,
        map_fp8_backend,
    )
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    patched = hasattr(Fp8MoeBackend, "HYPERGEMM")
    info: Dict[str, Any] = {"hypergemm_patch_present": patched}
    if patched:
        parser = FlexibleArgumentParser()
        EngineArgs.add_cli_args(parser)
        ns = parser.parse_args(["--model", "Qwen/Qwen3-30B-A3B-FP8", "--moe-backend", "hypergemm"])
        ea = EngineArgs.from_cli_args(ns)
        assert ea.moe_backend == "hypergemm", f"CLI parsed {ea.moe_backend!r}"
        kc = KernelConfig(moe_backend="hypergemm")
        assert kc.moe_backend == "hypergemm"
        assert map_fp8_backend("hypergemm") == Fp8MoeBackend.HYPERGEMM
        if _HAS_HYPERGEMM:
            assert backend_to_kernel_cls(Fp8MoeBackend.HYPERGEMM) == [HyperGemmFusedMoEExperts]
        info["cli_and_oracle_hypergemm"] = "PASS"
    else:
        info["cli_and_oracle_hypergemm"] = "UNPATCHED_NATIVE_VLLM"
    return info


def build_vllm_moe_layer(
    moe_backend: Optional[str],
    E: int,
    top_k: int,
    H: int,
    I: int,
    w13_q: torch.Tensor,
    w2_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_s: torch.Tensor,
    gate_w: torch.Tensor,
    prefix: str,
):
    from vllm.config import KernelConfig, ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    # When moe_backend is None / "auto", use default KernelConfig() (exact native vLLM default).
    kc = KernelConfig() if (moe_backend is None or moe_backend == "auto") else KernelConfig(moe_backend=moe_backend)
    vllm_cfg = VllmConfig(
        parallel_config=ParallelConfig(tensor_parallel_size=1),
        kernel_config=kc,
    )
    qcfg = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    with set_current_vllm_config(vllm_cfg):
        gate = GateLinear(
            input_size=H,
            output_size=E,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.gate",
        ).cuda()
        with torch.no_grad():
            gate.weight.copy_(gate_w)

        moe = FusedMoEFactory(
            shared_experts=None,
            gate=gate,
            num_experts=E,
            top_k=top_k,
            hidden_size=H,
            intermediate_size=I,
            renormalize=True,
            quant_config=qcfg,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.experts",
        ).cuda()

        re_mod = moe.routed_experts if hasattr(moe, "routed_experts") else moe
        with torch.no_grad():
            re_mod.w13_weight.copy_(w13_q)
            re_mod.w2_weight.copy_(w2_q)
            re_mod.w13_weight_scale_inv.copy_(w13_s)
            re_mod.w2_weight_scale_inv.copy_(w2_s)
        re_mod.quant_method.process_weights_after_loading(re_mod)
    return moe, re_mod, vllm_cfg


def run_single_group(
    group_name: str,
    moe_backend: Optional[str],
    *,
    reduction_mode: Optional[str],
    deterministic: Optional[bool],
    E: int,
    top_k: int,
    H: int,
    I: int,
    w13_q: torch.Tensor,
    w2_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_s: torch.Tensor,
    gate_w: torch.Tensor,
    x: torch.Tensor,
    router_logits: torch.Tensor,
    x_cg: torch.Tensor,
    rl_cg: torch.Tensor,
    ref_fp32: torch.Tensor,
    ref_bf16: torch.Tensor,
    profile_request: bool,
) -> Dict[str, Any]:
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend

    if reduction_mode is not None:
        os.environ["HYPERGEMM_VLLM_REDUCTION_MODE"] = reduction_mode
    if deterministic is not None:
        os.environ["HYPERGEMM_VLLM_DETERMINISTIC"] = "1" if deterministic else "0"
    if _HAS_HYPERGEMM:
        HyperGemmFusedMoEExperts.reset_call_count()

    moe, re_mod, vllm_cfg = build_vllm_moe_layer(
        moe_backend, E, top_k, H, I, w13_q, w2_q, w13_s, w2_s, gate_w, f"layer_{group_name}"
    )

    qm = re_mod.quant_method
    actual_backend = qm.fp8_backend.value if hasattr(qm.fp8_backend, "value") else str(qm.fp8_backend)
    experts_cls_name = qm.experts_cls.__name__ if getattr(qm, "experts_cls", None) is not None else "unknown"
    fused_experts_obj = getattr(getattr(qm, "moe_kernel", None), "fused_experts", None)
    fused_experts_name = type(fused_experts_obj).__name__ if fused_experts_obj is not None else "unknown"

    # For hybrid TritonOrDeepGemmExperts, also record which sub-branch `_select_experts_impl` picks!
    hybrid_selected_branch = None
    if hasattr(fused_experts_obj, "_select_experts_impl"):
        try:
            sub_impl = fused_experts_obj._select_experts_impl(x, re_mod.w13_weight, re_mod.w2_weight)
            hybrid_selected_branch = type(sub_impl).__name__
        except Exception as ex:
            hybrid_selected_branch = f"probe_error({ex})"

    if group_name.startswith("C_"):
        assert qm.fp8_backend == Fp8MoeBackend.HYPERGEMM, f"Silent fallback! Got {qm.fp8_backend}"
        assert isinstance(fused_experts_obj, HyperGemmFusedMoEExperts)
    elif group_name == "B_triton":
        assert qm.fp8_backend == Fp8MoeBackend.TRITON, f"Expected TRITON, got {qm.fp8_backend}"

    # Warmup first (separate from profiled request!)
    with set_current_vllm_config(vllm_cfg), set_forward_context(None, vllm_cfg):
        _ = moe(x, router_logits)
    torch.cuda.synchronize()

    # Real request forward (optionally wrapped in cudaProfilerStart..Stop for nsys kernel proof!)
    with set_current_vllm_config(vllm_cfg), set_forward_context(None, vllm_cfg):
        if profile_request:
            torch.cuda.cudart().cudaProfilerStart()
        y_eager = moe(x, router_logits)
        torch.cuda.synchronize()
        if profile_request:
            torch.cuda.cudart().cudaProfilerStop()

    hg_calls_after_eager = HyperGemmFusedMoEExperts.get_call_count() if _HAS_HYPERGEMM else 0
    if group_name.startswith("C_"):
        assert hg_calls_after_eager >= 2, f"Expected >=2 HyperGEMM calls, got {hg_calls_after_eager}"
    else:
        assert hg_calls_after_eager == 0, f"Unexpected HyperGEMM call in baseline {group_name}!"

    rel_fp32, cos_fp32 = _metrics(y_eager, ref_fp32)
    rel_bf16, cos_bf16 = _metrics(y_eager, ref_bf16)

    if group_name == "C_hypergemm":
        assert rel_fp32 <= 5e-3 and cos_fp32 >= 0.9999, f"C_hypergemm FP32 parity failed: {rel_fp32}"
    elif group_name == "C_bf16_atomic":
        assert rel_fp32 <= 7e-3 and cos_fp32 >= 0.9999, f"C_bf16_atomic FP32 parity failed: {rel_fp32}"

    # CUDA Graph capture & replay verification (T_cg=16)
    cg_supported = True
    cg_bitwise_equal = None
    cg_rel_l2 = None
    cg_error = None
    if not profile_request:
        try:
            with set_current_vllm_config(vllm_cfg), set_forward_context(None, vllm_cfg):
                y_cg_eager = moe(x_cg, rl_cg).clone()
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _ = moe(x_cg, rl_cg)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    y_cg_out = moe(x_cg, rl_cg)
                torch.cuda.synchronize()
                y_cg_out.zero_()
                g.replay()
                torch.cuda.synchronize()
            cg_rel_l2, _ = _metrics(y_cg_out, y_cg_eager)
            cg_bitwise_equal = bool(torch.equal(y_cg_out, y_cg_eager))
            if group_name == "C_hypergemm":
                assert cg_bitwise_equal, f"C_hypergemm CG replay != eager (rel_l2={cg_rel_l2})"
        except Exception as ex:
            cg_supported = False
            cg_error = str(ex)
            if group_name == "C_hypergemm":
                raise

    # Check weight quantization state after process_weights_after_loading (e.g., E8M0 scale conversion!)
    w13_s_dtype = str(getattr(re_mod, "w13_weight_scale_inv", getattr(re_mod, "w13_weight_scale", None)).dtype) if hasattr(re_mod, "w13_weight_scale_inv") or hasattr(re_mod, "w13_weight_scale") else "unknown"
    w13_s_shape = list(getattr(re_mod, "w13_weight_scale_inv", getattr(re_mod, "w13_weight_scale", torch.empty(0))).shape)

    rec = {
        "group": group_name,
        "requested_backend": moe_backend or "auto",
        "actual_fp8_backend": actual_backend,
        "actual_experts_cls": experts_cls_name,
        "actual_fused_experts_cls": fused_experts_name,
        "hybrid_selected_branch": hybrid_selected_branch,
        "w13_scale_post_load_dtype": w13_s_dtype,
        "w13_scale_post_load_shape": w13_s_shape,
        "reduction_mode": reduction_mode,
        "deterministic": deterministic,
        "hypergemm_calls_eager": hg_calls_after_eager,
        "hypergemm_calls_total": HyperGemmFusedMoEExperts.get_call_count() if _HAS_HYPERGEMM else 0,
        "rel_l2_vs_fp32_ref": rel_fp32,
        "cos_vs_fp32_ref": cos_fp32,
        "rel_l2_vs_unquant_bf16": rel_bf16,
        "cos_vs_unquant_bf16": cos_bf16,
        "cudagraph_supported": cg_supported,
        "cudagraph_bitwise_equal": cg_bitwise_equal,
        "cudagraph_rel_l2": cg_rel_l2,
        "cudagraph_error": cg_error,
    }
    print(
        f"[{group_name}] backend={actual_backend} experts={fused_experts_name}"
        + (f" (branch={hybrid_selected_branch})" if hybrid_selected_branch else "")
        + f" | scale_dtype={w13_s_dtype} | rel_l2(FP32ref)={rel_fp32:.4e} cos={cos_fp32:.6f}"
        + f" | rel_l2(BF16ref)={rel_bf16:.4e} | CG_eq={cg_bitwise_equal} | hg_calls={rec['hypergemm_calls_total']}",
        flush=True,
    )
    del moe, re_mod
    torch.cuda.empty_cache()
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", choices=sorted(SHAPES.keys()), default="small")
    ap.add_argument(
        "--group",
        choices=["all", "A_auto", "B_triton", "C_hypergemm", "C_bf16_atomic"],
        default="all",
    )
    ap.add_argument("--profile-request", action="store_true", help="Wrap ONLY post-warmup request in cudaProfilerStart/Stop (requires single --group)")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if args.profile_request and args.group == "all":
        ap.error("--profile-request requires selecting a single --group (A_auto, B_triton, C_hypergemm, or C_bf16_atomic)")

    import vllm
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.v1.worker.workspace import init_workspace_manager

    cli_info = verify_cli_and_oracle_if_patched()
    deep_gemm_info: Dict[str, Any] = {}
    try:
        from vllm.utils import deep_gemm as dg_util
        deep_gemm_info = {
            "has_deep_gemm": bool(dg_util.has_deep_gemm()),
            "is_deep_gemm_supported": bool(dg_util.is_deep_gemm_supported()),
            "is_deep_gemm_e8m0_used": bool(dg_util.is_deep_gemm_e8m0_used()),
            "vllm_use_deep_gemm_e8m0_env": os.environ.get("VLLM_USE_DEEP_GEMM_E8M0", "<unset>"),
        }
    except Exception as ex:
        deep_gemm_info = {"error": str(ex)}

    fl_ver = "not_installed"
    try:
        import flashinfer
        fl_ver = getattr(flashinfer, "__version__", "unknown")
    except Exception:
        pass

    hg_file = hypergemm.__file__ if _HAS_HYPERGEMM else "not_installed"
    hg_c_file = getattr(getattr(hypergemm, "_C", None), "__file__", "not_installed") if _HAS_HYPERGEMM else "not_installed"
    print(
        f"Real vLLM={vllm.__version__} | torch={torch.__version__} | flashinfer={fl_ver} | "
        f"patch={cli_info['hypergemm_patch_present']} | shape={args.shape} | group={args.group}",
        flush=True,
    )
    print(f"  python={sys.executable} | hypergemm={hg_file} | _C={hg_c_file}", flush=True)

    init_workspace_manager(torch.device("cuda"))
    if not torch.distributed.is_initialized():
        # Pick unique port per PID to avoid collisions across sequential runs.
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

    sp = SHAPES[args.shape]
    E, top_k, H, I, T_eager, T_cg = sp["E"], sp["top_k"], sp["H"], sp["I"], sp["T_eager"], sp["T_cg"]

    torch.manual_seed(2026)
    scale1 = 0.5 / math.sqrt(H / 64.0)
    scale2 = 0.5 / math.sqrt(I / 64.0)
    # Stage BF16 source on CPU to keep 16 GB VRAM clean on Qwen3-30B (E=128) dimensions.
    w13_bf16_cpu = (torch.randn((E, 2 * I, H), dtype=torch.bfloat16) * scale1).contiguous()
    w2_bf16_cpu = (torch.randn((E, H, I), dtype=torch.bfloat16) * scale2).contiguous()
    w13_q, w13_s = _quant_fp8_128x128(w13_bf16_cpu.cuda())
    w2_q, w2_s = _quant_fp8_128x128(w2_bf16_cpu.cuda())
    gate_w = (torch.randn((E, H), device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()

    x = (torch.randn((T_eager, H), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    router_logits = F.linear(x, gate_w)
    x_cg = (torch.randn((T_cg, H), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    rl_cg = F.linear(x_cg, gate_w)

    ref_fp32 = _ref_vllm_fp8_moe_fp32(x, router_logits, w13_q, w2_q, w13_s, w2_s, top_k, renormalize=True)
    ref_bf16 = _ref_vllm_unquant_bf16(x, router_logits, w13_bf16_cpu, w2_bf16_cpu, top_k, renormalize=True)

    groups_to_run = (
        ["A_auto", "C_hypergemm", "B_triton", "C_bf16_atomic"]
        if args.group == "all"
        else [args.group]
    )
    results: Dict[str, Any] = {}
    for gname in groups_to_run:
        if gname == "A_auto":
            rec = run_single_group(
                "A_auto", None, reduction_mode=None, deterministic=None,
                E=E, top_k=top_k, H=H, I=I, w13_q=w13_q, w2_q=w2_q, w13_s=w13_s, w2_s=w2_s,
                gate_w=gate_w, x=x, router_logits=router_logits, x_cg=x_cg, rl_cg=rl_cg,
                ref_fp32=ref_fp32, ref_bf16=ref_bf16, profile_request=args.profile_request,
            )
        elif gname == "B_triton":
            rec = run_single_group(
                "B_triton", "triton", reduction_mode=None, deterministic=None,
                E=E, top_k=top_k, H=H, I=I, w13_q=w13_q, w2_q=w2_q, w13_s=w13_s, w2_s=w2_s,
                gate_w=gate_w, x=x, router_logits=router_logits, x_cg=x_cg, rl_cg=rl_cg,
                ref_fp32=ref_fp32, ref_bf16=ref_bf16, profile_request=args.profile_request,
            )
        elif gname == "C_hypergemm":
            rec = run_single_group(
                "C_hypergemm", "hypergemm", reduction_mode="fp32_det", deterministic=True,
                E=E, top_k=top_k, H=H, I=I, w13_q=w13_q, w2_q=w2_q, w13_s=w13_s, w2_s=w2_s,
                gate_w=gate_w, x=x, router_logits=router_logits, x_cg=x_cg, rl_cg=rl_cg,
                ref_fp32=ref_fp32, ref_bf16=ref_bf16, profile_request=args.profile_request,
            )
        elif gname == "C_bf16_atomic":
            rec = run_single_group(
                "C_bf16_atomic", "hypergemm", reduction_mode="bf16_atomic", deterministic=False,
                E=E, top_k=top_k, H=H, I=I, w13_q=w13_q, w2_q=w2_q, w13_s=w13_s, w2_s=w2_s,
                gate_w=gate_w, x=x, router_logits=router_logits, x_cg=x_cg, rl_cg=rl_cg,
                ref_fp32=ref_fp32, ref_bf16=ref_bf16, profile_request=args.profile_request,
            )
        results[gname] = rec

    payload = {
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "flashinfer_version": fl_ver,
        "python_executable": sys.executable,
        "hypergemm_file": hg_file,
        "hypergemm_c_file": hg_c_file,
        "shape_name": args.shape,
        "shape_dims": sp,
        **cli_info,
        "deep_gemm_runtime": deep_gemm_info,
        "groups": results,
    }
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    print("REAL vLLM A/B/C INTEGRATION VERIFICATION: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
