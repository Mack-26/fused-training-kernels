"""Plain-PyTorch reference implementations. These are the correctness oracles for every kernel
and the "eager" baseline in benchmarks."""
import torch
import torch.nn.functional as F


def _acc(t: torch.Tensor) -> torch.dtype:
    """Compute dtype: at least fp32, fp64 stays fp64."""
    return torch.promote_types(t.dtype, torch.float32)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.to(_acc(x))
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.to(xf.dtype)
    return y.to(x.dtype)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    a = _acc(gate)
    return (F.silu(gate.to(a)) * up.to(a)).to(gate.dtype)


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, S, H, D]; cos/sin: [S, D/2]. Rotate-half convention (Llama / HF).
    half = x.shape[-1] // 2
    a = _acc(x)
    x1, x2 = x[..., :half].to(a), x[..., half:].to(a)
    c, s = cos[None, :, None, :].to(a), sin[None, :, None, :].to(a)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


def apply_rope(q, k, cos, sin):
    return _rotate(q, cos, sin), _rotate(k, cos, sin)


def linear_cross_entropy(h, w, target, ignore_index: int = -100):
    logits = (h @ w.T).to(_acc(h))
    return F.cross_entropy(logits, target, ignore_index=ignore_index)
