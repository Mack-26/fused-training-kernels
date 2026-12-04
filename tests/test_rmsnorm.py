import pytest
import torch

from ftk import ops, reference

BACKENDS = ["triton", "cuda"]
TOL = {torch.float32: dict(atol=1e-5, rtol=1e-5), torch.bfloat16: dict(atol=2e-2, rtol=2e-2)}


def _run(fn, x, w, dy):
    x = x.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    y = fn(x, w)
    y.backward(dy)
    return y, x.grad, w.grad


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 3000), (4, 128, 2048), (16384, 4096)])
def test_rmsnorm_matches_reference(backend, dtype, shape):
    torch.manual_seed(0)
    H = shape[-1]
    x = torch.randn(shape, device="cuda", dtype=dtype)
    w = (1 + 0.1 * torch.randn(H, device="cuda")).to(dtype)
    dy = torch.randn(shape, device="cuda", dtype=dtype)
    y_ref, dx_ref, dw_ref = _run(reference.rmsnorm, x, w, dy)
    y, dx, dw = _run(lambda a, b: ops.rmsnorm(a, b, backend=backend), x, w, dy)
    tol = TOL[dtype]
    torch.testing.assert_close(y, y_ref, **tol)
    torch.testing.assert_close(dx, dx_ref, **tol)
    # dw sums over all rows, so compare relative to its scale
    scale = dw_ref.float().abs().max().item()
    assert (dw.float() - dw_ref.float()).abs().max().item() <= tol["atol"] * scale + 1e-4


@pytest.mark.parametrize("backend", BACKENDS)
def test_rmsnorm_noncontiguous_input(backend):
    torch.manual_seed(0)
    t = torch.randn(256, 8, 1024, device="cuda")
    x = t.transpose(0, 1)  # [8, 256, 1024], non-contiguous
    assert not x.is_contiguous()
    w = torch.randn(1024, device="cuda")
    dy = torch.randn(8, 256, 1024, device="cuda")
    y_ref, dx_ref, dw_ref = _run(reference.rmsnorm, x, w, dy)
    y, dx, dw = _run(lambda a, b: ops.rmsnorm(a, b, backend=backend), x, w, dy)
    torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dx, dx_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dw, dw_ref, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rmsnorm_weight_grad_fp32_accumulation(backend):
    # bf16 inputs over 16384 rows: dw must be accumulated in fp32, not bf16
    torch.manual_seed(0)
    N, H = 16384, 2048
    x = torch.randn(N, H, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(H, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(N, H, device="cuda", dtype=torch.bfloat16)
    _, _, dw = _run(lambda a, b: ops.rmsnorm(a, b, backend=backend), x, w, dy)
    xd = x.double()
    rstd = torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + 1e-6)
    dw_exact = (dy.double() * xd * rstd).sum(0)
    rel = (dw.double() - dw_exact).norm() / dw_exact.norm()
    assert rel < 1e-2, rel.item()


def test_rmsnorm_module():
    m = ops.RMSNorm(512).cuda()
    x = torch.randn(3, 512, device="cuda")
    torch.testing.assert_close(m(x), reference.rmsnorm(x, m.weight), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rmsnorm_zero_rows(backend):
    x = torch.randn(0, 512, device="cuda", requires_grad=True)
    w = torch.randn(512, device="cuda", requires_grad=True)
    y = ops.rmsnorm(x, w, backend=backend)
    y.sum().backward()
    assert y.shape == (0, 512) and w.grad.abs().max().item() == 0.0
