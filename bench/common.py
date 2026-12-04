"""Shared benchmarking helpers.

Two timings per measurement:
  ms        wall time: triton.testing.do_bench (CUDA events, L2 flushed between reps), median.
            Includes Python/launch overhead, so it moves with host CPU load.
  graph_ms  GPU time: the same call captured in a CUDA graph and replayed
            (triton.testing.do_bench_cudagraph), median. No host overhead, so this is what the
            bandwidth numbers use. (No L2 flush between replays; at 16K tokens every operand is
            larger than the 50 MB L2.)

Bandwidth: "achieved GB/s" uses the *minimum* bytes each op must move to/from HBM
(every input read once, every output written once), divided by measured time. It is the
standard effective-bandwidth metric for memory-bound kernels; % of peak is against the
H100 SXM5 HBM3 spec of 3.35 TB/s.
"""
import json
from pathlib import Path

import torch
import triton

H100_PEAK_GBPS = 3350.0
RESULTS = Path(__file__).resolve().parents[1] / "results"


def time_ms(fn) -> float:
    return triton.testing.do_bench(fn, warmup=25, rep=200, return_mode="median")


def graph_ms(fn):
    """GPU time via CUDA-graph replay, or None if the call can't be captured."""
    try:
        fn()
        torch.cuda.synchronize()
        return triton.testing.do_bench_cudagraph(fn, rep=200, return_mode="median")
    except Exception:
        torch.cuda.synchronize()
        return None


def peak_mem_mb(fn) -> float:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


# Minimum HBM traffic (bytes). n = elements of one activation tensor, b = bytes/element.
def bytes_rmsnorm(N, H, b, bwd):
    fwd = 2 * N * H * b + H * b          # read x, w; write y
    if not bwd:
        return fwd
    return fwd + 3 * N * H * b + 2 * H * b  # read dy, x; write dx; (w read, dw write)


def bytes_swiglu(n, b, bwd):
    fwd = 3 * n * b                       # read gate, up; write y
    return fwd + (5 * n * b if bwd else 0)  # read dy, gate, up; write dgate, dup


def bytes_rope(nq, nk, b):
    return 2 * (nq + nk) * b              # read + write q and k


def write(name: str, payload: dict) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(payload, indent=2))
    return path
