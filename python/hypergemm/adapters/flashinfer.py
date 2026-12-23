"""Out-of-tree FlashInfer 0.7.8 `MoERunner` adapter for HyperGEMM.

Subclasses `flashinfer.fused_moe.runners.MoERunner` (lazy/optional import so
`hypergemm` carries zero hard dependency on `flashinfer`). Uses FlashInfer's
canonical `up_gate` weight order (`w1_order="up_gate"`), automatically selects
`w_scale_layout="KN"` when consuming a `sm12x_fp8` weight view alias (matching
FlashInfer 0.7.8 `_validate_sm12x_fp8_weight_view`: `[E, K//128, N//128]`) and
`"NK"` for native `hypergemm_fp8` views, and supports both BF16 and pre-quantized
FP8 (`E4M3FN` + `1x128` FP32 `hidden_states_scale`) plus contiguous expert
parallelism (`local_expert_offset`, `local_num_experts`).

Requires `do_finalize=True` (matching `SM12xFp8Runner`, because FlashInfer 0.7.8
`do_finalize=False` expects an inverse-map tuple `[gemm2, weights, inv_map]`;
for raw unfinalized `(fc2_out, token_map, m_offsets)` call `hypergemm.fused_moe_fp8`
directly).
"""
from __future__ import annotations

import math
from typing import Any, ClassVar, List, Optional, Tuple, Type

import torch

import hypergemm

try:
    from flashinfer.autotuner import TuningConfig as _TuningConfig
    from flashinfer.fused_moe.api import (
        ActivationConfig as _ActivationConfig,
        MoEActivationPack as _MoEActivationPack,
        MoEConfig as _MoEConfig,
        MoEWeightPack as _MoEWeightPack,
        QuantFormat as _QuantFormat,
        RoutingInputMode as _RoutingInputMode,
        SwiGLU as _SwiGLU,
    )
    from flashinfer.fused_moe.runners import MoERunner as _MoERunner
    from flashinfer.tllm_enums import DEFAULT_SWIGLU_LIMIT as _DEFAULT_SWIGLU_LIMIT

    _HAS_FLASHINFER = True
    _BaseRunner = _MoERunner
except ImportError:
    _HAS_FLASHINFER = False
    _TuningConfig = None
    _ActivationConfig = object
    _MoEActivationPack = Any
    _MoEConfig = Any
    _MoEWeightPack = Any
    _QuantFormat = None
    _RoutingInputMode = None
    _SwiGLU = None
    _DEFAULT_SWIGLU_LIMIT = 3.4028234663852886e38

    class _BaseRunner:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "flashinfer is required to instantiate HyperGemmFp8MoERunner "
                "(tested with flashinfer-python 0.7.8)."
            )


class _PackedMoEInputs(list):
    """Per-call packed input list carrying resolved weight-scale layout without extra state on runner."""

    def __init__(self, items: List[Any], *, w_scale_layout: str) -> None:
        super().__init__(items)
        self.w_scale_layout = w_scale_layout


class HyperGemmFp8MoERunner(_BaseRunner):
    """FlashInfer 0.7.8 `MoERunner` backed by `hypergemm.fused_moe_fp8` (exact FP32 scales)."""

    backend_key: ClassVar[str] = "hypergemm_fp8"
    weight_view_aliases: ClassVar[Tuple[str, ...]] = ("sm12x_fp8",)
    supported_routing_modes: ClassVar[Tuple[Any, ...]] = (
        (_RoutingInputMode.PackedPrecomputed,) if _HAS_FLASHINFER else ()
    )
    supported_quant_variants: ClassVar[Tuple[Tuple[Any, Any], ...]] = (
        ((_QuantFormat.DeepSeekFp8, _QuantFormat.DeepSeekFp8),) if _HAS_FLASHINFER else ()
    )
    supported_output_formats: ClassVar[Tuple[Any, ...]] = (
        (_QuantFormat.BF16,) if _HAS_FLASHINFER else ()
    )
    supported_activation_classes: ClassVar[Tuple[Type[Any], ...]] = (
        (_SwiGLU,) if _HAS_FLASHINFER else ()
    )
    supports_fused_shared_experts: ClassVar[bool] = False
    supports_expert_parallelism: ClassVar[bool] = True
    supports_per_token_scale: ClassVar[bool] = False
    required_weight_keys: ClassVar[Tuple[str, ...]] = (
        "w1_weight",
        "w1_weight_sf",
        "w2_weight",
        "w2_weight_sf",
    )

    def __init__(
        self,
        config: Any,
        device: torch.device,
        *,
        deterministic: bool = True,
        reduction_mode: str = "auto",
        tile_policy: str = "auto",
    ) -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"HyperGemmFp8MoERunner requires a CUDA device, got {device}.")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.deterministic = deterministic
        self.reduction_mode = reduction_mode
        self.tile_policy = tile_policy
        self._need_fp32_scratch = (
            bool(config.finalize.do_finalize)
            and (not deterministic)
            and (reduction_mode in ("auto", "fp32_atomic"))
        )
        self.tuning_config = _TuningConfig(use_cuda_graph=True)

    def _check_activation_parameters(self) -> None:
        act = self.config.activation
        alpha = getattr(act, "alpha", 1.0)
        beta = getattr(act, "beta", 0.0)
        limit = getattr(act, "limit", _DEFAULT_SWIGLU_LIMIT)
        if not (math.isclose(alpha, 1.0) and math.isclose(beta, 0.0)):
            raise NotImplementedError(
                f"HyperGemmFp8MoERunner only supports standard SwiGLU (alpha=1, beta=0), "
                f"got alpha={alpha}, beta={beta}."
            )
        if limit is not None and not math.isinf(limit) and limit < 1e30:
            raise NotImplementedError(
                f"HyperGemmFp8MoERunner does not support clamped SwiGLU (limit={limit})."
            )

    def _check_support(self) -> None:
        super()._check_support()
        major, minor = torch.cuda.get_device_capability(self.device)
        if (major, minor) not in ((12, 0), (12, 1)):
            raise RuntimeError(
                f"HyperGemmFp8MoERunner requires SM120 or SM121, got SM{major}{minor}."
            )
        if self.config.quant.swizzled_scale_factors is True:
            raise NotImplementedError(
                "HyperGemmFp8MoERunner requires unswizzled FP32 block scale factors."
            )
        if not self.config.finalize.do_finalize:
            raise NotImplementedError(
                "HyperGemmFp8MoERunner requires do_finalize=True (matching SM12xFp8Runner; "
                "call hypergemm.fused_moe_fp8(..., do_finalize=False) directly for raw tuples)."
            )
        if self.config.experts.intermediate_size <= 0 or self.config.experts.intermediate_size % 128 != 0:
            raise ValueError(
                "HyperGemmFp8MoERunner requires intermediate_size > 0 and % 128 == 0, "
                f"got {self.config.experts.intermediate_size}."
            )

    def _build(self) -> None:
        # Kernels are AOT-compiled in hypergemm._C; nothing to JIT-compile here.
        pass

    def _resolve_weight_view(self, weights: Any) -> Optional[Tuple[dict, str]]:
        for key in (self.backend_key, *self.weight_view_aliases):
            try:
                view = weights.get_view(key)
            except KeyError:
                continue
            if view is not None and all(k in view for k in self.required_weight_keys):
                return view, key
        return None

    def accepts(self, act: Any, weights: Any) -> bool:
        if act.routing_input_mode not in self.supported_routing_modes:
            return False
        if act.hidden_states_q.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            return False
        if act.hidden_states_q.dtype is torch.float8_e4m3fn and act.hidden_states_scale is None:
            return False
        if act.hidden_states_q.dtype is torch.bfloat16 and act.hidden_states_scale is not None:
            return False
        if (
            act.hidden_states_q.dim() != 2
            or act.hidden_states_q.shape[1] <= 0
            or act.hidden_states_q.shape[1] % 128 != 0
        ):
            return False
        if act.topk_ids is None or act.topk_weights is None:
            return False
        if act.topk_weights.dtype is not torch.float32:
            return False
        if act.topk_ids.dim() != 2 or act.topk_ids.shape[1] != self.config.routing.top_k:
            return False
        return self._resolve_weight_view(weights) is not None

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile: Any) -> List[Any]:
        self._require_built()
        return [-1]

    def pack_inputs(self, act: Any, weights: Any) -> List[Any]:
        self._require_built()
        self._validate_pack_contract(act)
        x = act.hidden_states_q
        if x.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError(
                f"HyperGemmFp8MoERunner expects bfloat16 or float8_e4m3fn hidden_states, got {x.dtype}."
            )
        if x.dtype is torch.float8_e4m3fn and act.hidden_states_scale is None:
            raise ValueError("Pre-quantized FP8 hidden_states requires hidden_states_scale.")
        if x.dtype is torch.bfloat16 and act.hidden_states_scale is not None:
            raise ValueError("BF16 hidden_states must have hidden_states_scale=None.")
        if act.topk_ids is None or act.topk_weights is None:
            raise ValueError("PackedPrecomputed routing requires topk_ids and topk_weights.")
        if act.topk_weights.dtype is not torch.float32:
            raise TypeError(f"Expected FP32 topk_weights, got {act.topk_weights.dtype}.")
        if act.topk_ids.shape[1] != self.config.routing.top_k:
            raise ValueError(
                f"topk_ids.shape[1] ({act.topk_ids.shape[1]}) != config.routing.top_k ({self.config.routing.top_k})."
            )

        resolved = self._resolve_weight_view(weights)
        if resolved is None:
            # Delegate to FlashInfer's error reporting.
            weights.get_view(self.backend_key)
            raise KeyError(f"Missing weight view for {self.backend_key}.")
        view, view_key = resolved
        w_scale_layout = "KN" if view_key == "sm12x_fp8" else "NK"

        w1 = view["w1_weight"]
        w1_sf = view["w1_weight_sf"]
        w2 = view["w2_weight"]
        w2_sf = view["w2_weight_sf"]
        T, H = x.shape
        E_local = w1.shape[0]
        I = w1.shape[1] // 2
        expected_local = self.config.experts.local_num_experts or self.config.routing.num_experts
        if E_local != expected_local:
            raise ValueError(f"w1.shape[0] ({E_local}) != expected local_num_experts ({expected_local}).")
        if w1.shape[1] != 2 * self.config.experts.intermediate_size:
            raise ValueError(
                f"w1.shape[1] ({w1.shape[1]}) != 2 * intermediate_size ({2 * self.config.experts.intermediate_size})."
            )
        top_k = act.topk_ids.shape[1]
        prequant = x.dtype is torch.float8_e4m3fn
        ids = act.topk_ids if act.topk_ids.dtype is torch.int32 else act.topk_ids.to(torch.int32)
        ws_bytes = hypergemm.moe_workspace_bytes(
            T, E_local, top_k, H, I, self._need_fp32_scratch, prequant
        )
        workspace = torch.empty((ws_bytes,), dtype=torch.uint8, device=x.device)
        out = (
            act.output
            if act.output is not None
            else torch.empty((T, H), dtype=torch.bfloat16, device=x.device)
        )
        return _PackedMoEInputs(
            [x, ids, act.topk_weights, w1, w1_sf, w2, w2_sf, workspace, out, act.hidden_states_scale],
            w_scale_layout=w_scale_layout,
        )

    def forward(
        self,
        inputs: List[Any],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._require_built()
        if tactic != -1:
            raise ValueError(f"HyperGemmFp8MoERunner supports only tactic -1, got {tactic}.")
        x, ids, topk_weights, w1, w1_sf, w2, w2_sf, workspace, out, a1_scale = inputs[:10]
        w_scale_layout = getattr(inputs, "w_scale_layout", "NK")
        # FlashInfer canonical w1 layout is [up, gate] along dim 1 -> w1_order="up_gate".
        return hypergemm.fused_moe_fp8(
            x,
            w1,
            w2,
            w1_sf,
            w2_sf,
            ids,
            topk_weights,
            a1_scale=a1_scale,
            w_scale_layout=w_scale_layout,
            w1_order="up_gate",
            local_expert_offset=int(self.config.experts.local_expert_offset),
            do_finalize=True,
            deterministic=self.deterministic,
            reduction_mode=self.reduction_mode,
            tile_policy=self.tile_policy,
            workspace=workspace,
            out=out,
        )
