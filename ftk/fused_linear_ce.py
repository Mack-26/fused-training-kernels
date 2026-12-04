"""Fused linear + cross-entropy: loss = CE(hidden @ weight.T, target) without ever holding the
full [N, V] logits tensor.

Rows are processed in chunks. For each chunk the logits are produced by one GEMM, turned into
their gradient in place by a Triton kernel, and immediately consumed by two GEMMs
(grad_hidden and grad_weight). Gradients are therefore computed during the forward pass and
the backward pass only scales them by grad_output. Peak extra memory is one [chunk, V] buffer
instead of [N, V] logits (+ an fp32 copy + its gradient in the eager path)."""
import torch

from ftk.triton.cross_entropy import cross_entropy_fwd_bwd_


def default_chunk_size(N: int, H: int, V: int) -> int:
    # size the logits chunk to roughly the size of the hidden-states tensor
    n_chunks = max(1, -(-V // H))
    c = max(1, -(-N // n_chunks))
    return 1 << (c - 1).bit_length()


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
        # weight gradient accumulated in fp32 across chunks
        grad_weight = torch.zeros(V, H, device=hidden.device, dtype=torch.float32)
        losses = torch.empty(N, device=hidden.device, dtype=torch.float32)
        buf = torch.empty(min(c, N), V, device=hidden.device, dtype=hidden.dtype)
        for s in range(0, N, c):
            e = min(s + c, N)
            hc = hidden[s:e]
            logits = torch.matmul(hc, weight.t(), out=buf[: e - s])
            losses[s:e] = cross_entropy_fwd_bwd_(logits, target[s:e], scale, ignore_index)
            torch.matmul(logits, weight, out=grad_hidden[s:e])
            if hidden.dtype == torch.float32:
                grad_weight.addmm_(logits.t(), hc)
            else:
                # bf16 GEMM inputs, fp32 accumulator read and written in place (no temp)
                torch.addmm(grad_weight, logits.t(), hc, out_dtype=torch.float32, out=grad_weight)
        ctx.save_for_backward(grad_hidden, grad_weight)
        ctx.weight_dtype = weight.dtype
        return losses.sum() * scale[0]

    @staticmethod
    def backward(ctx, grad_out):
        grad_hidden, grad_weight = ctx.saved_tensors
        grad_hidden = grad_hidden * grad_out.to(grad_hidden.dtype)
        grad_weight = (grad_weight * grad_out).to(ctx.weight_dtype)
        return grad_hidden, grad_weight, None, None, None
