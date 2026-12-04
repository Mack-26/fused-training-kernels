"""Fused linear + cross-entropy: loss = CE(hidden @ weight.T, target) without ever holding the
full [N, V] logits tensor.

Rows are processed in chunks. For each chunk the logits are produced by one GEMM, turned into
their gradient in place by a Triton kernel, and immediately consumed by two GEMMs
(grad_hidden and grad_weight). Gradients are therefore computed during the forward pass and
the backward pass only scales them by grad_output. Peak extra memory is one [chunk, V] buffer
instead of [N, V] logits (+ an fp32 copy + its gradient in the eager path)."""
import torch

from ftk.triton.cross_entropy import cross_entropy_fwd_bwd_


# Above this many chunks, low-precision inputs accumulate the weight gradient in fp32.
MAX_LOWP_ACCUM_CHUNKS = 4

# Target logits-chunk size in elements (2^28 = 512 MiB in bf16).
CHUNK_ELEMS = 1 << 28


def default_chunk_size(N: int, H: int, V: int) -> int:
    """Rows per chunk. Each chunk costs one read-modify-write of the full [V, H] fp32
    weight-gradient accumulator, so chunks must be large: sizing chunks to the hidden-state
    tensor (c ~ N*H/V rows, 128 rows at V=128256) made the dW GEMMs ~10x slower on H100.
    Instead, take the largest power of two with c*V <= 2^28, capped at what N needs."""
    c = 1 << max(0, (CHUNK_ELEMS // V).bit_length() - 1)
    return max(1, min(c, 1 << (N - 1).bit_length()))


class FusedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, target, ignore_index, chunk_size):
        N, H = hidden.shape
        V = weight.shape[0]
        hidden = hidden.contiguous()
        target = target.contiguous()
        c = chunk_size or default_chunk_size(N, H, V)
        n_valid = (target != ignore_index).sum()
        scale = (1.0 / n_valid.clamp(min=1).float()).reshape(1)

        grad_hidden = torch.empty_like(hidden)
        # Weight-gradient accumulator. cuBLAS accumulates each chunk's GEMM in fp32
        # internally; across chunks we add in fp32 only when there are many chunks. With few
        # chunks the extra bf16 roundings are below bf16 noise and skipping the [V, H] fp32
        # buffer saves 4*V*H bytes (2 GiB for V=128256, H=4096).
        n_chunks = -(-N // c)
        acc_fp32 = hidden.dtype != torch.float32 and n_chunks > MAX_LOWP_ACCUM_CHUNKS
        grad_weight = torch.zeros(V, H, device=hidden.device,
                                  dtype=torch.float32 if acc_fp32 else weight.dtype)
        losses = torch.empty(N, device=hidden.device, dtype=torch.float32)
        buf = torch.empty(min(c, N), V, device=hidden.device, dtype=hidden.dtype)
        for s in range(0, N, c):
            e = min(s + c, N)
            hc = hidden[s:e]
            logits = torch.matmul(hc, weight.t(), out=buf[: e - s])
            losses[s:e] = cross_entropy_fwd_bwd_(logits, target[s:e], scale, ignore_index)
            torch.matmul(logits, weight, out=grad_hidden[s:e])
            if not acc_fp32:
                grad_weight.addmm_(logits.t(), hc)
            else:
                # bf16 GEMM inputs, fp32 accumulator read and written in place (no temp)
                torch.addmm(grad_weight, logits.t(), hc, out_dtype=torch.float32, out=grad_weight)
        del buf
        # cast once and free the fp32 accumulator before returning, so it never coexists
        # with the rest of the backward pass
        grad_weight = grad_weight.to(weight.dtype)
        ctx.save_for_backward(grad_hidden, grad_weight)
        return losses.sum() * scale[0]

    @staticmethod
    def backward(ctx, grad_out):
        grad_hidden, grad_weight = ctx.saved_tensors
        # in place on our own saved buffers (no new allocation, no host sync); a second
        # backward through the same graph is unsupported, as with other fused-CE kernels
        grad_hidden.mul_(grad_out.to(grad_hidden.dtype))
        grad_weight.mul_(grad_out.to(grad_weight.dtype))
        return grad_hidden, grad_weight, None, None, None
