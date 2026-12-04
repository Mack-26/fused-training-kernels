"""Autograd-aware entry points. Each op takes a `backend` argument selecting the Triton or
hand-written CUDA C++ implementation; both expose the same fwd/bwd function signatures."""
import torch
from torch import nn

from ftk.triton import rmsnorm as _tr_rmsnorm


def _rmsnorm_impl(backend: str):
    if backend == "triton":
        return _tr_rmsnorm.rmsnorm_fwd, _tr_rmsnorm.rmsnorm_bwd
    if backend == "cuda":
        from ftk.cuda import ext
        e = ext()
        return e.rmsnorm_fwd, e.rmsnorm_bwd
    raise ValueError(f"unknown backend {backend!r}")


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps, backend):
        fwd, _ = _rmsnorm_impl(backend)
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        y, rstd = fwd(x2, w.contiguous(), eps)
        ctx.save_for_backward(x2, w, rstd)
        ctx.shape, ctx.backend = shape, backend
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x2, w, rstd = ctx.saved_tensors
        _, bwd = _rmsnorm_impl(ctx.backend)
        dx, dw = bwd(dy.reshape(x2.shape).contiguous(), x2, w.contiguous(), rstd)
        return dx.view(ctx.shape), dw, None, None


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, backend: str = "triton"):
    return _RMSNormFn.apply(x, weight, eps, backend)


class RMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6, backend: str = "triton"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.eps, self.backend = eps, backend

    def forward(self, x):
        return rmsnorm(x, self.weight, self.eps, self.backend)


# ---------------------------------------------------------------- SwiGLU
def _swiglu_impl(backend: str):
    if backend == "triton":
        from ftk.triton import swiglu as m
        return m.swiglu_fwd, m.swiglu_bwd
    if backend == "cuda":
        from ftk.cuda import ext
        e = ext()
        return e.swiglu_fwd, e.swiglu_bwd
    raise ValueError(f"unknown backend {backend!r}")


class _SwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, backend):
        gate, up = gate.contiguous(), up.contiguous()
        fwd, _ = _swiglu_impl(backend)
        ctx.save_for_backward(gate, up)
        ctx.backend = backend
        return fwd(gate, up)

    @staticmethod
    def backward(ctx, dy):
        gate, up = ctx.saved_tensors
        _, bwd = _swiglu_impl(ctx.backend)
        dg, du = bwd(dy.contiguous(), gate, up)
        return dg, du, None


def swiglu(gate: torch.Tensor, up: torch.Tensor, backend: str = "triton") -> torch.Tensor:
    return _SwiGLUFn.apply(gate, up, backend)


# ---------------------------------------------------------------- RoPE (in place)
class _RoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        from ftk.triton.rope import rope
        rope(x, cos, sin, out=x)  # in place: no new activation tensor
        ctx.mark_dirty(x)
        ctx.save_for_backward(cos, sin)
        return x

    @staticmethod
    def backward(ctx, dx):
        from ftk.triton.rope import rope
        cos, sin = ctx.saved_tensors
        # out of place: autograd may share `dx` with other branches of the graph
        return rope(dx.contiguous(), cos, sin, inverse=True), None, None


def apply_rope(q, k, cos, sin):
    """In-place rotary embedding. q: [B,S,Hq,D], k: [B,S,Hk,D], cos/sin: [S, D/2]."""
    return _RoPEFn.apply(q, cos, sin), _RoPEFn.apply(k, cos, sin)


# ---------------------------------------------------------------- fused linear + CE
@torch.compiler.disable  # opaque to torch.compile: the chunk loop runs eagerly (graph break)
def fused_linear_cross_entropy(hidden, weight, target, ignore_index: int = -100,
                               chunk_size: int | None = None):
    """Mean cross-entropy of (hidden @ weight.T) vs target without materializing the logits.
    hidden: [N, H], weight: [V, H], target: [N] int64."""
    from ftk.fused_linear_ce import FusedLinearCrossEntropy
    return FusedLinearCrossEntropy.apply(hidden, weight, target, ignore_index, chunk_size)
