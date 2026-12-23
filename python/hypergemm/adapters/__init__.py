"""Optional out-of-tree framework adapters for HyperGEMM (vLLM and FlashInfer)."""

__all__ = ["HyperGemmFp8MoERunner", "HyperGemmFusedMoEExperts"]


def __getattr__(name: str):
    if name == "HyperGemmFp8MoERunner":
        from .flashinfer import HyperGemmFp8MoERunner

        return HyperGemmFp8MoERunner
    if name == "HyperGemmFusedMoEExperts":
        from .vllm import HyperGemmFusedMoEExperts

        return HyperGemmFusedMoEExperts
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
