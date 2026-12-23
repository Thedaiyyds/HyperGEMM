"""Shared benchmark utilities: L2 flush, cold/hot CUDA event timing, CUDA Graph, NVML."""
import math
import subprocess
from typing import Callable, Dict, List, Tuple
import numpy as np
import torch

# RTX 5060 Ti Phase-1 empirical ceilings (for roofline reporting)
EMPIRICAL_BW_GBS = 426.1
EMPIRICAL_TF_LEGACY = 105.1
EMPIRICAL_TF_SF = 205.0


class L2Flusher:
    def __init__(self, mib: int = 128, device: str = "cuda"):
        self.buf = torch.empty((mib * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
        self.val = 1

    def flush(self) -> None:
        self.val = (self.val + 1) & 0x7FFFFFFF
        self.buf.fill_(self.val)


def _stats_us(ms_list: List[float]) -> Tuple[float, float]:
    arr = np.array(ms_list, dtype=np.float64) * 1000.0
    p50 = float(np.median(arr))
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
    return p50, iqr


def bench_cold_hot(
    fn: Callable[[], object],
    flusher: L2Flusher,
    cold_iters: int = 25,
    hot_iters: int = 25,
    warmup_ms: float = 40.0,
) -> Dict[str, float]:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); fn(); e.record(); e.synchronize()
    probe = max(s.elapsed_time(e), 0.005)
    warm = max(5, min(200, int(math.ceil(warmup_ms / probe))))
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()

    ci = cold_iters if probe < 2.0 else max(8, min(cold_iters, int(250.0 / (probe + 0.3))))
    ss = [torch.cuda.Event(enable_timing=True) for _ in range(ci)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(ci)]
    for i in range(ci):
        flusher.flush()
        ss[i].record(); fn(); ee[i].record()
    torch.cuda.synchronize()
    cold_p50, cold_iqr = _stats_us([ss[i].elapsed_time(ee[i]) for i in range(ci)])

    hi = hot_iters if probe < 2.0 else max(8, min(hot_iters, int(250.0 / probe)))
    ss = [torch.cuda.Event(enable_timing=True) for _ in range(hi)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(hi)]
    for i in range(hi):
        ss[i].record(); fn(); ee[i].record()
    torch.cuda.synchronize()
    hot_p50, hot_iqr = _stats_us([ss[i].elapsed_time(ee[i]) for i in range(hi)])
    return {"cold_us": cold_p50, "cold_iqr": cold_iqr, "hot_us": hot_p50, "hot_iqr": hot_iqr}


def bench_cudagraph(
    fn: Callable[[], object],
    flusher: L2Flusher,
    cold_iters: int = 30,
    hot_iters: int = 40,
) -> Dict[str, float]:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        fn()
    torch.cuda.synchronize()
    return bench_cold_hot(g.replay, flusher, cold_iters=cold_iters, hot_iters=hot_iters)


def nvml_snapshot() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=3,
        ).strip()
        return out
    except Exception as ex:
        return f"unavailable ({ex})"


def make_routing_counts(E: int, T: int, top_k: int, dist: str) -> List[int]:
    M_tot = T * top_k
    if dist == "uniform":
        base, rem = divmod(M_tot, E)
        return [base + (1 if i < rem else 0) for i in range(E)]
    if dist == "topk_only":
        return [T] * top_k + [0] * (E - top_k)
    if dist.startswith("zipf_"):
        alpha = float(dist.split("_")[1])
        ranks = np.arange(1, E + 1, dtype=np.float64)
        p = ranks ** (-alpha)
        p /= p.sum()
        rem_tot = M_tot
        caps = np.full(E, T, dtype=np.int64)
        counts = np.zeros(E, dtype=np.int64)
        active = np.ones(E, dtype=bool)
        while rem_tot > 0:
            pa = p * active
            if pa.sum() == 0:
                break
            pa /= pa.sum()
            raw = pa * rem_tot
            add = np.minimum(np.floor(raw).astype(np.int64), caps - counts)
            if add.sum() == 0:
                idx = int(np.argmax(np.where(active & (counts < caps), raw - np.floor(raw), -1.0)))
                counts[idx] += 1
                rem_tot -= 1
            else:
                counts += add
                rem_tot -= int(add.sum())
            active = counts < caps
        return counts.tolist()
    raise ValueError(f"Unknown dist: {dist}")


def counts_to_topk_ids(counts: List[int], T: int, top_k: int, device: str = "cuda") -> torch.Tensor:
    assert sum(counts) == T * top_k and max(counts) <= T
    tokens = [[] for _ in range(T)]
    loads = np.zeros(T, dtype=np.int32)
    for e in sorted(range(len(counts)), key=lambda i: -counts[i]):
        c = counts[e]
        if c == 0:
            continue
        idxs = np.argpartition(loads, c - 1)[:c]
        for t in idxs:
            tokens[t].append(e)
            loads[t] += 1
    return torch.from_numpy(np.array(tokens, dtype=np.int32)).to(device)
