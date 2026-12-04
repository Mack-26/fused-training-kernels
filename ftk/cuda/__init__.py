"""JIT-compiled CUDA C++ extension (csrc/). Built once per machine and cached in
TORCH_EXTENSIONS_DIR."""
import functools
from pathlib import Path

_CSRC = Path(__file__).resolve().parents[2] / "csrc"


@functools.cache
def ext():
    from torch.utils.cpp_extension import load

    sources = sorted(str(p) for p in _CSRC.glob("*.cu")) + [str(_CSRC / "bindings.cpp")]
    return load(
        name="ftk_cuda",
        sources=sources,
        extra_include_paths=[str(_CSRC)],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-lineinfo", "--expt-relaxed-constexpr", "-std=c++20"],
        verbose=False,
    )
