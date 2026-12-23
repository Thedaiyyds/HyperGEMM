"""Out-of-tree vLLM FusedMoEExpertsModular adapter for HyperGEMM (verified on vLLM 0.35.0).

Covers standard [T, H] MoE execution (TP and AllGather EP) for exact FP32-scale
DeepSeek-style Block FP8 (1x128 activation, 128x128 weight) on Blackwell SM120/SM121.
Non-contiguous EP / EPLB `expert_map` remapping is applied here prior to calling the
core kernel (`local_expert_offset=0`). DeepEP pre-dispatched masked execution is not
wired into this v1 adapter (use `hypergemm.fp8_grouped_gemm_nt_masked` directly).

Import is kept optional: when `vllm` is not installed, a minimal fallback base class
is used solely so local contract unit tests can exercise the adapter before real
vLLM end-to-end verification.
"""
from __future__ import annotations

import atexit
import json
import os
from typing import Any, Optional, Tuple

import torch

import hypergemm

try:
    from vllm.model_executor.layers.fused_moe import modular_kernel as _mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation as _MoEActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8Dynamic128Sym as _kFp8Dynamic128Sym,
        kFp8Static128BlockSym as _kFp8Static128BlockSym,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceNoOP as _TopKWeightAndReduceNoOP,
    )
    from vllm.platforms import current_platform as _current_platform

    _HAS_VLLM = True
    _BaseExperts = _mk.FusedMoEExpertsModular
except ImportError:
    _HAS_VLLM = False
    _mk = None
    _MoEActivation = None
    _kFp8Dynamic128Sym = None
    _kFp8Static128BlockSym = None
    _TopKWeightAndReduceNoOP = None
    _current_platform = None

    class _BaseExperts:  # type: ignore[no-redef]
        """Lightweight fallback base class when vLLM is not installed (dev/mock only)."""

        def __init__(self, moe_config: Any, quant_config: Any) -> None:
            self.moe_config = moe_config
            self.quant_config = quant_config
            self.block_shape = getattr(quant_config, "block_shape", None)
            self.w1_scale = getattr(quant_config, "w1_scale", None)
            self.w2_scale = getattr(quant_config, "w2_scale", None)


class HyperGemmFusedMoEExperts(_BaseExperts):
    """Exact FP32-scale Block FP8 Fused MoE experts backed by `hypergemm.fused_moe_fp8`."""

    _total_calls: int = 0
    _hit_log_registered: bool = False
    _last_hit_meta: dict[str, Any] = {}
    _config_calls: dict[Tuple[str, bool, str, str, str], dict[str, Any]] = {}

    def __init__(
        self,
        moe_config: Any,
        quant_config: Any,
        *,
        deterministic: Optional[bool] = None,
        reduction_mode: Optional[str] = None,
        tile_policy: Optional[str] = None,
    ) -> None:
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        block_shape = list(self.block_shape) if self.block_shape is not None else None
        if block_shape != [128, 128]:
            raise ValueError(
                f"HyperGemmFusedMoEExperts requires block_shape=[128, 128], got {block_shape}."
            )
        quant_dtype = getattr(quant_config, "quant_dtype", torch.float8_e4m3fn)
        if quant_dtype is not torch.float8_e4m3fn:
            raise ValueError(
                f"HyperGemmFusedMoEExperts requires float8_e4m3fn weights, got {quant_dtype}."
            )
        env_rmode = os.environ.get("HYPERGEMM_VLLM_REDUCTION_MODE", "").strip()
        env_det = os.environ.get("HYPERGEMM_VLLM_DETERMINISTIC", "").strip()
        env_pol = os.environ.get("HYPERGEMM_VLLM_TILE_POLICY", "").strip()

        resolved_rmode = reduction_mode if reduction_mode is not None else (env_rmode or "auto")
        if deterministic is not None:
            resolved_det = deterministic
        elif env_det != "":
            resolved_det = env_det.lower() not in ("0", "false", "no")
        elif resolved_rmode in ("fp32_atomic", "bf16_atomic"):
            resolved_det = False
        else:
            resolved_det = True

        self.deterministic = resolved_det
        self.reduction_mode = resolved_rmode
        self.tile_policy = tile_policy if tile_policy is not None else (env_pol or "auto")
        self._need_fp32_scratch = (not self.deterministic) and (
            self.reduction_mode in ("auto", "fp32_atomic")
        )
        self._call_count = 0

    @classmethod
    def get_call_count(cls) -> int:
        return cls._total_calls

    @classmethod
    def reset_call_count(cls) -> None:
        cls._total_calls = 0
        cls._last_hit_meta = {}
        cls._config_calls = {}

    @classmethod
    def _flush_hit_log(cls) -> None:
        log_path = os.environ.get("HYPERGEMM_VLLM_HIT_LOG", "").strip()
        if not log_path or not cls._config_calls:
            return
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                for meta in cls._config_calls.values():
                    rec = {
                        "event": "atexit_summary",
                        "pid": os.getpid(),
                        **meta,
                    }
                    f.write(json.dumps(rec) + "\n")
        except OSError:
            pass

    def _record_hit(
        self, T: int, H: int, I: int, E_local: int, top_k: int
    ) -> None:
        self._call_count += 1
        HyperGemmFusedMoEExperts._total_calls += 1
        run_id = os.environ.get("HYPERGEMM_VLLM_RUN_ID", "").strip()
        stage = os.environ.get("HYPERGEMM_VLLM_STAGE", "").strip()
        cfg_key = (self.reduction_mode, bool(self.deterministic), self.tile_policy, run_id, stage)
        entry = HyperGemmFusedMoEExperts._config_calls.get(cfg_key)
        is_first_for_cfg = entry is None
        if is_first_for_cfg:
            entry = {
                "calls": 1,
                "deterministic": bool(self.deterministic),
                "reduction_mode": self.reduction_mode,
                "tile_policy": self.tile_policy,
                "H": int(H),
                "I": int(I),
                "E_local": int(E_local),
                "top_k": int(top_k),
                "last_T": int(T),
            }
            if run_id:
                entry["run_id"] = run_id
            if stage:
                entry["stage"] = stage
            HyperGemmFusedMoEExperts._config_calls[cfg_key] = entry
        else:
            entry["calls"] = int(entry["calls"]) + 1
            entry["last_T"] = int(T)
        HyperGemmFusedMoEExperts._last_hit_meta = entry

        if is_first_for_cfg:
            if not HyperGemmFusedMoEExperts._hit_log_registered:
                HyperGemmFusedMoEExperts._hit_log_registered = True
                atexit.register(HyperGemmFusedMoEExperts._flush_hit_log)
            # Emit immediate first-hit record per distinct (config, run_id, stage).
            log_path = os.environ.get("HYPERGEMM_VLLM_HIT_LOG", "").strip()
            if log_path:
                try:
                    rec = {
                        "event": "first_hit",
                        "pid": os.getpid(),
                        **entry,
                    }
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                except OSError:
                    pass

    @property
    def expects_unquantized_inputs(self) -> bool:
        # HyperGEMM fuses BF16 -> FP8 1x128 dynamic quantization with Stage-0 routing,
        # while still accepting pre-quantized FP8 inputs if a1q_scale is passed.
        return True

    @staticmethod
    def activation_format() -> Any:
        if _HAS_VLLM:
            return _mk.FusedMoEActivationFormat.Standard
        return "Standard"

    @staticmethod
    def _supports_shape(hidden_dim: int) -> bool:
        return hidden_dim > 0 and (hidden_dim % 128 == 0)

    @staticmethod
    def _supports_current_device() -> bool:
        if _HAS_VLLM:
            return bool(
                _current_platform.is_cuda()
                and _current_platform.is_device_capability_family(120)
            )
        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability()
        return major == 12

    @staticmethod
    def _supports_quant_scheme(weight_key: Any, activation_key: Any) -> bool:
        if _HAS_VLLM:
            return (weight_key, activation_key) == (
                _kFp8Static128BlockSym,
                _kFp8Dynamic128Sym,
            )
        return (weight_key, activation_key) == ("kFp8Static128BlockSym", "kFp8Dynamic128BlockSym")

    @staticmethod
    def _supports_activation(activation: Any) -> bool:
        if _HAS_VLLM:
            return activation == _MoEActivation.SILU
        return activation in ("silu", "SILU")

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: Any) -> bool:
        if getattr(moe_parallel_config, "use_deepep_ht_kernels", False) or getattr(
            moe_parallel_config, "use_deepep_ll_kernels", False
        ):
            return False
        return True

    def finalize_weight_and_reduce_impl(self) -> Any:
        if _HAS_VLLM:
            return _TopKWeightAndReduceNoOP()
        return None

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: Any,
        activation: Any,
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
        # vLLM calls workspace_shapes with N = 2 * intermediate_size for gated SILU.
        # Preserve first dimension == M when non-zero so vLLM activation chunking works.
        if M <= 0:
            return ((0,), (0,), (0, K))
        inter = N // 2
        ws_bytes = hypergemm.moe_workspace_bytes(
            M, local_num_experts, topk, K, inter, self._need_fp32_scratch, False
        )
        # vLLM allocates workspace13 in in_dtype (BF16 = 2 B/elem); size conservatively for uint8 view.
        elems_per_tok = max(1, (ws_bytes + 2 * M - 1) // (2 * M))
        workspace13 = (M, elems_per_tok)
        workspace2 = (0,)
        output = (M, K)
        return (workspace13, workspace2, output)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: Any,
        global_num_experts: int,
        expert_map: Optional[torch.Tensor],
        a1q_scale: Optional[torch.Tensor],
        a2_scale: Optional[torch.Tensor],
        workspace13: Optional[torch.Tensor],
        workspace2: Optional[torch.Tensor],
        expert_tokens_meta: Any,
        apply_router_weight_on_input: bool,
    ) -> torch.Tensor:
        if not self._supports_activation(activation):
            raise NotImplementedError(
                f"HyperGemmFusedMoEExperts only supports SILU/SwiGLU, got {activation}."
            )
        if a2_scale is not None:
            raise ValueError("HyperGemmFusedMoEExperts computes dynamic a2_scale internally; expected None.")
        if self.w1_scale is None or self.w2_scale is None:
            raise ValueError("HyperGemmFusedMoEExperts requires quant_config.w1_scale and w2_scale.")

        ids = topk_ids
        if ids.dtype is not torch.int32:
            ids = ids.to(torch.int32)
        if expert_map is not None:
            # Non-contiguous EP / EPLB remap: guard negative/OOB padded topk_ids -> -1 (ignored).
            emap = expert_map if expert_map.dtype is torch.int32 else expert_map.to(torch.int32)
            ids64 = ids.to(torch.int64)
            n_map = emap.numel()
            if n_map == 0:
                ids = torch.full_like(ids, -1, dtype=torch.int32)
            else:
                valid = (ids64 >= 0) & (ids64 < n_map)
                ids = torch.where(valid, emap[ids64.clamp(0, n_map - 1)], -1).contiguous()

        wts = topk_weights if topk_weights.dtype is torch.float32 else topk_weights.to(torch.float32)

        ws_u8: Optional[torch.Tensor] = None
        if (
            workspace13 is not None
            and workspace13.numel() > 0
            and workspace13.is_contiguous()
            and (workspace13.data_ptr() & 15) == 0
        ):
            ws_u8 = workspace13.view(torch.uint8).reshape(-1)
            T, H = hidden_states.shape
            E_local, two_I, _ = w1.shape
            prequant = hidden_states.dtype is torch.float8_e4m3fn
            need = hypergemm.moe_workspace_bytes(
                T, E_local, ids.shape[1], H, two_I // 2, self._need_fp32_scratch, prequant
            )
            if ws_u8.numel() < need:
                ws_u8 = None  # Fall back to CUDACachingAllocator if caller supplied a smaller scratch.

        # Record backend hit (zero overhead after first call; enables multi-process vLLM hit proof).
        self._record_hit(
            hidden_states.shape[0],
            hidden_states.shape[1],
            w1.shape[1] // 2,
            w1.shape[0],
            ids.shape[1],
        )

        # vLLM w1 packs [gate, up] along dim 1 -> w1_order="gate_up".
        return hypergemm.fused_moe_fp8(
            hidden_states,
            w1,
            w2,
            self.w1_scale,
            self.w2_scale,
            ids,
            wts,
            a1_scale=a1q_scale,
            w1_order="gate_up",
            apply_router_weight_on_input=apply_router_weight_on_input,
            local_expert_offset=0,
            do_finalize=True,
            deterministic=self.deterministic,
            reduction_mode=self.reduction_mode,
            tile_policy=self.tile_policy,
            workspace=ws_u8,
            out=output,
        )


def fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Thin dense Block-FP8 linear helper backed by `hypergemm.fp8_gemm_nt`."""
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()
    xs2d = x_scale.reshape(-1, x_scale.shape[-1]) if x_scale.dim() > 2 else x_scale
    y = hypergemm.fp8_gemm_nt(x2d, weight, xs2d, weight_scale, out_dtype=out_dtype)
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y.reshape(*orig_shape[:-1], weight.shape[0])
