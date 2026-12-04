import torch

from ftk import env, reference


def test_rope_reference_matches_complex_form():
    torch.manual_seed(0)
    B, S, H, D = 2, 16, 4, 64
    q = torch.randn(B, S, H, D, dtype=torch.float64)
    k = torch.randn(B, S, 2, D, dtype=torch.float64)
    theta = torch.randn(S, D // 2, dtype=torch.float64)
    cos, sin = theta.cos(), theta.sin()
    q_out, k_out = reference.apply_rope(q, k, cos, sin)

    def complex_rope(x):
        # rotate-half convention pairs element i with element i + D/2
        xc = torch.complex(x[..., : D // 2], x[..., D // 2 :])
        rot = xc * torch.polar(torch.ones_like(theta), theta)[None, :, None, :]
        return torch.cat([rot.real, rot.imag], dim=-1)

    torch.testing.assert_close(q_out, complex_rope(q))
    torch.testing.assert_close(k_out, complex_rope(k))


def test_linear_cross_entropy_ignores_masked_rows():
    torch.manual_seed(0)
    h = torch.randn(6, 8, dtype=torch.float64)
    w = torch.randn(10, 8, dtype=torch.float64)
    t = torch.tensor([1, -100, 3, -100, 9, 0])
    keep = t != -100
    expected = torch.nn.functional.cross_entropy(h[keep] @ w.T, t[keep])
    torch.testing.assert_close(reference.linear_cross_entropy(h, w, t), expected)


def test_env_capture_keys():
    info = env.capture()
    for key in ("gpu", "driver", "torch", "triton", "cuda", "git_commit", "timestamp"):
        assert key in info, key
    assert "H100" in info["gpu"] or info["gpu"]
