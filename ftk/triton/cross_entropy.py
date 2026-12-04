"""Row-wise softmax cross-entropy that overwrites the logits with their gradient, in place.

For each row: an online (single-pass) max / log-sum-exp over the vocabulary in BLOCK-sized
tiles, the loss lse - logit[target], then a second pass writing
    dlogits = scale * (softmax(logits) - onehot(target)),
with scale = 1 / n_valid (0 for ignored rows). `scale` is read from device memory, so the
host never synchronizes to count valid targets."""
import torch
import triton
import triton.language as tl


@triton.jit
def _ce_fwd_bwd_kernel(LOGITS, stride, TARGET, LOSS, SCALE, V, ignore_index,
                       BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ptr = LOGITS + row * stride
    t = tl.load(TARGET + row)
    ignored = t == ignore_index
    t_safe = tl.where(ignored, 0, t)
    scale = tl.where(ignored, 0.0, tl.load(SCALE))

    m = tl.full([], float("-inf"), tl.float32)
    acc = tl.full([], 0.0, tl.float32)
    for off in range(0, V, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        x = tl.load(ptr + cols, mask=cols < V, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        acc = acc * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    lse = m + tl.log(acc)
    x_t = tl.load(ptr + t_safe).to(tl.float32)
    tl.store(LOSS + row, tl.where(ignored, 0.0, lse - x_t))

    for off in range(0, V, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < V
        x = tl.load(ptr + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.exp(x - lse)
        g = tl.where(cols == t_safe, g - 1.0, g) * scale
        tl.store(ptr + cols, g.to(LOGITS.dtype.element_ty), mask=mask)


def cross_entropy_fwd_bwd_(logits: torch.Tensor, target: torch.Tensor, scale: torch.Tensor,
                           ignore_index: int) -> torch.Tensor:
    """logits: [c, V] (row stride 1 in V), overwritten with dloss/dlogits. Returns per-row loss
    [c] fp32 (0 for ignored rows)."""
    c, V = logits.shape
    loss = torch.empty(c, device=logits.device, dtype=torch.float32)
    _ce_fwd_bwd_kernel[(c,)](logits, logits.stride(0), target, loss, scale, V, ignore_index,
                             BLOCK=4096, num_warps=8)
    return loss
