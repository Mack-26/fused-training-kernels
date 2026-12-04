import pytest
import torch

from ftk import ops, reference

BACKENDS = ["triton", "cuda"]
TOL = {torch.float32: dict(atol=1e-5, rtol=1e-5), torch.bfloat16: dict(atol=2e-2, rtol=2e-2)}


def _run(fn, gate, up, dy):
    g = gate.detach().clone().requires_grad_(True)
    u = up.detach().clone().requires_grad_(True)
    y = fn(g, u)
    y.backward(dy)
    return y, g.grad, u.grad


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 3000), (8, 512, 8192)])
def test_swiglu_matches_reference(backend, dtype, shape):
    torch.manual_seed(0)
    gate = torch.randn(shape, device="cuda", dtype=dtype)
    up = torch.randn(shape, device="cuda", dtype=dtype)
    dy = torch.randn(shape, device="cuda", dtype=dtype)
    ref = _run(reference.swiglu, gate, up, dy)
    out = _run(lambda g, u: ops.swiglu(g, u, backend=backend), gate, up, dy)
    for a, b in zip(out, ref):
        torch.testing.assert_close(a, b, **TOL[dtype])


@pytest.mark.parametrize("backend", BACKENDS)
def test_swiglu_noncontiguous_halves_of_fused_projection(backend):
    torch.manual_seed(0)
    fused = torch.randn(4, 64, 2 * 1000, device="cuda")  # [.., 2*I] output of a fused gate/up proj
    gate, up = fused[..., :1000], fused[..., 1000:]
    assert not up.is_contiguous()
    dy = torch.randn(4, 64, 1000, device="cuda")
    ref = _run(reference.swiglu, gate, up, dy)
    out = _run(lambda g, u: ops.swiglu(g, u, backend=backend), gate, up, dy)
    for a, b in zip(out, ref):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
