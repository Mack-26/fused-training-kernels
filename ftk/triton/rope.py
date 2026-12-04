"""Rotary position embedding (rotate-half convention), applied in place to q and k.

One program per token (b, s): cos/sin for that position are loaded once and reused for every
query and key head (GQA-aware: Hq and Hk may differ). Backward is the inverse rotation
(sin -> -sin) applied in place to the incoming gradients, so no activations are saved."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rope_kernel(Q, K, COS, SIN, S, Hq, Hk, sign,
                 D: tl.constexpr, HALF: tl.constexpr, BHQ: tl.constexpr, BHK: tl.constexpr):
    tok = tl.program_id(0).to(tl.int64)
    s = tok % S
    d = tl.arange(0, HALF)
    c = tl.load(COS + s * HALF + d)[None, :]
    sn = tl.load(SIN + s * HALF + d)[None, :] * sign

    hq = tl.arange(0, BHQ)[:, None]
    mq = hq < Hq
    base = Q + tok * Hq * D + hq * D + d[None, :]
    x1 = tl.load(base, mask=mq, other=0.0).to(tl.float32)
    x2 = tl.load(base + HALF, mask=mq, other=0.0).to(tl.float32)
    tl.store(base, (x1 * c - x2 * sn).to(Q.dtype.element_ty), mask=mq)
    tl.store(base + HALF, (x2 * c + x1 * sn).to(Q.dtype.element_ty), mask=mq)

    hk = tl.arange(0, BHK)[:, None]
    mk = hk < Hk
    base = K + tok * Hk * D + hk * D + d[None, :]
    x1 = tl.load(base, mask=mk, other=0.0).to(tl.float32)
    x2 = tl.load(base + HALF, mask=mk, other=0.0).to(tl.float32)
    tl.store(base, (x1 * c - x2 * sn).to(K.dtype.element_ty), mask=mk)
    tl.store(base + HALF, (x2 * c + x1 * sn).to(K.dtype.element_ty), mask=mk)


def rope_(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
          inverse: bool = False) -> None:
    """In place. q: [B,S,Hq,D], k: [B,S,Hk,D] contiguous; cos/sin: [S, D/2] fp32."""
    B, S, Hq, D = q.shape
    Hk = k.shape[2]
    assert q.is_contiguous() and k.is_contiguous(), "rope_ works in place on contiguous q/k"
    assert D % 2 == 0 and (D // 2) & (D // 2 - 1) == 0, "head_dim/2 must be a power of two"
    cos = cos.float().contiguous()
    sin = sin.float().contiguous()
    _rope_kernel[(B * S,)](q, k, cos, sin, S, Hq, Hk, -1.0 if inverse else 1.0,
                           D=D, HALF=D // 2, BHQ=triton.next_power_of_2(Hq),
                           BHK=triton.next_power_of_2(Hk), num_warps=4)
