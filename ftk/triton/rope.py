"""Rotary position embedding (rotate-half convention), applied in place.

One program per token (b, s): cos/sin for that position are loaded once and reused for all
heads of the tensor. Backward is the inverse rotation (sin -> -sin), written to a fresh
tensor (the incoming gradient may be shared with other autograd branches, so it must not be
modified), and no activations are saved. q and k are rotated by separate launches:
PyTorch autograd only allows an in-place Function on a view (q/k are views of projection
outputs) if it returns a single tensor."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rope_kernel(X, OUT, COS, SIN, S, NH, sign,
                 D: tl.constexpr, HALF: tl.constexpr, BH: tl.constexpr):
    tok = tl.program_id(0).to(tl.int64)
    s = tok % S
    d = tl.arange(0, HALF)
    c = tl.load(COS + s * HALF + d)[None, :]
    sn = tl.load(SIN + s * HALF + d)[None, :] * sign
    h = tl.arange(0, BH)[:, None]
    m = h < NH
    off = tok * NH * D + h * D + d[None, :]
    x1 = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(X + off + HALF, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + off, (x1 * c - x2 * sn).to(OUT.dtype.element_ty), mask=m)
    tl.store(OUT + off + HALF, (x2 * c + x1 * sn).to(OUT.dtype.element_ty), mask=m)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False,
         out: torch.Tensor | None = None) -> torch.Tensor:
    """Rotate x: [B, S, H, D] contiguous; cos/sin: [S, D/2]. Writes to `out` (pass x itself
    for in place); allocates a new tensor if out is None."""
    B, S, NH, D = x.shape
    assert x.is_contiguous(), "rope expects a contiguous [B, S, H, D] tensor"
    assert D % 2 == 0 and (D // 2) & (D // 2 - 1) == 0, "head_dim/2 must be a power of two"
    assert cos.shape == (S, D // 2) and sin.shape == (S, D // 2), "cos/sin must be [S, D/2]"
    out = torch.empty_like(x) if out is None else out
    _rope_kernel[(B * S,)](x, out, cos.float().contiguous(), sin.float().contiguous(), S, NH,
                           -1.0 if inverse else 1.0, D=D, HALF=D // 2,
                           BH=triton.next_power_of_2(NH), num_warps=4)
    return out
