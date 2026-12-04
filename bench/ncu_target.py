"""Runs each fused kernel once (fwd + bwd) at Llama-8B-like shapes, for Nsight Compute."""
import torch

from ftk import ops

N, H, I = 16384, 4096, 14336
dt = torch.bfloat16
x = torch.randn(N, H, device="cuda", dtype=dt, requires_grad=True)
w = torch.randn(H, device="cuda", dtype=dt, requires_grad=True)
g = torch.randn(N, I, device="cuda", dtype=dt, requires_grad=True)
u = torch.randn(N, I, device="cuda", dtype=dt, requires_grad=True)
q = torch.randn(8, 2048, 32, 128, device="cuda", dtype=dt)
k = torch.randn(8, 2048, 8, 128, device="cuda", dtype=dt)
ang = torch.rand(2048, 64, device="cuda")
for be in ("triton", "cuda"):
    y = ops.rmsnorm(x, w, 1e-6, backend=be)
    torch.autograd.grad(y, [x, w], torch.randn_like(y))
    y = ops.swiglu(g, u, backend=be)
    torch.autograd.grad(y, [g, u], torch.randn_like(y))
ops.apply_rope(q, k, ang.cos(), ang.sin())
torch.cuda.synchronize()
