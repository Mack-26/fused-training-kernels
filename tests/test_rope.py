import pytest
import torch

from ftk import ops, reference

TOL = {torch.float32: dict(atol=1e-5, rtol=1e-5), torch.bfloat16: dict(atol=2e-2, rtol=2e-2)}


def _cos_sin(S, D, device="cuda"):
    inv = 1.0 / (10000 ** (torch.arange(0, D, 2, device=device).float() / D))
    ang = torch.arange(S, device=device).float()[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("B,S", [(2, 2048), (3, 1)])
def test_rope_matches_reference_gqa(dtype, B, S):
    torch.manual_seed(0)
    Hq, Hk, D = 32, 8, 128
    cos, sin = _cos_sin(S, D)
    q0 = torch.randn(B, S, Hq, D, device="cuda", dtype=dtype)
    k0 = torch.randn(B, S, Hk, D, device="cuda", dtype=dtype)
    dq = torch.randn_like(q0)
    dk = torch.randn_like(k0)

    qr, kr = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True)
    oq, ok = reference.apply_rope(qr, kr, cos, sin)
    (oq * dq).sum().backward(retain_graph=True)
    (ok * dk).sum().backward()

    # in-place op needs non-leaf inputs: route through a cheap identity
    ql, kl = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True)
    q, k = ql * 1, kl * 1
    tq, tk = ops.apply_rope(q, k, cos, sin)
    ((tq.float() * dq.float()).sum() + (tk.float() * dk.float()).sum()).backward()

    torch.testing.assert_close(tq, oq, **TOL[dtype])
    torch.testing.assert_close(tk, ok, **TOL[dtype])
    torch.testing.assert_close(ql.grad, qr.grad, **TOL[dtype])
    torch.testing.assert_close(kl.grad, kr.grad, **TOL[dtype])


def test_rope_is_in_place():
    cos, sin = _cos_sin(16, 64)
    q = torch.randn(1, 16, 4, 64, device="cuda")
    k = torch.randn(1, 16, 2, 64, device="cuda")
    pq, pk = q.data_ptr(), k.data_ptr()
    oq, ok = ops.apply_rope(q, k, cos, sin)
    assert oq.data_ptr() == pq and ok.data_ptr() == pk


def test_rope_on_views_of_projection_outputs():
    # in a model q/k are .view()s of linear outputs; in-place autograd must accept views
    torch.manual_seed(0)
    B, S, Hq, Hk, D = 2, 32, 4, 2, 64
    cos, sin = _cos_sin(S, D)
    x = torch.randn(B, S, 128, device="cuda", requires_grad=True)
    wq = torch.randn(Hq * D, 128, device="cuda")
    wk = torch.randn(Hk * D, 128, device="cuda")

    def run(rope):
        x.grad = None
        q = (x @ wq.t()).view(B, S, Hq, D)
        k = (x @ wk.t()).view(B, S, Hk, D)
        oq, ok = rope(q, k, cos, sin)
        (oq.square().sum() + ok.pow(3).sum()).backward()
        return oq.detach(), ok.detach(), x.grad.clone()

    for a, b in zip(run(ops.apply_rope), run(reference.apply_rope)):
        torch.testing.assert_close(a, b, atol=1e-3, rtol=1e-4)


def test_rope_backward_does_not_corrupt_shared_upstream_gradient():
    # AddBackward hands the *same* gradient tensor to both branches; rotating it in place
    # would hand the other branch an inverse-rotated gradient
    torch.manual_seed(0)
    cos, sin = _cos_sin(16, 64)
    q0 = torch.randn(1, 16, 4, 64, device="cuda", requires_grad=True)
    k0 = torch.randn(1, 16, 2, 64, device="cuda", requires_grad=True)
    y = torch.randn(1, 16, 4, 64, device="cuda", requires_grad=True)
    c = torch.randn(1, 16, 4, 64, device="cuda")
    r = y * 1  # created before rope, so autograd runs rope's backward first
    oq, _ = ops.apply_rope(q0 * 1, k0 * 1, cos, sin)
    (((oq + r) * c).sum()).backward()
    torch.testing.assert_close(y.grad, c)
