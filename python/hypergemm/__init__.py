"""HyperGEMM: SM120 exact FP32-scale Block FP8 GEMM and Fused MoE operators."""
import torch  # noqa: F401 - ensure libtorch is loaded before _C
from . import _C  # noqa: F401 - registers torch.ops.hypergemm

from .ops import (
    device_info,
    fp8_gemm_nt,
    fp8_gemm_nt_legacy_ref,
    fp8_grouped_gemm_nt_contiguous,
    fp8_grouped_gemm_nt_masked,
    fused_moe_fp8,
    grouped_gemm_workspace_bytes,
    moe_workspace_bytes,
)

__version__ = "0.1.0.dev0"
__all__ = [
    "__version__",
    "device_info",
    "fp8_gemm_nt",
    "fp8_gemm_nt_legacy_ref",
    "fp8_grouped_gemm_nt_contiguous",
    "fp8_grouped_gemm_nt_masked",
    "fused_moe_fp8",
    "grouped_gemm_workspace_bytes",
    "moe_workspace_bytes",
]
