import pytest
import torch

from ftk import ops, reference

TOL = {torch.float32: dict(atol=1e-4, rtol=1e-4), torch.bfloat16: dict(atol=3e-2, rtol=3e-2)}


def _grads(fn, h, w, t):
    h = h.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    loss = fn(h, w, t)
    loss.backward()
    return loss, h.grad, w.grad


def _rel_err(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("chunk_size", [None, 100])
def test_fused_ce_matches_reference(dtype, chunk_size):
    torch.manual_seed(0)
    N, H, V = 1024, 2048, 32000
    h = torch.randn(N, H, device="cuda", dtype=dtype)
    w = (torch.randn(V, H, device="cuda") * H**-0.5).to(dtype)
    t = torch.randint(0, V, (N,), device="cuda")
    t[::7] = -100
    loss_r, dh_r, dw_r = _grads(reference.linear_cross_entropy, h, w, t)
    loss, dh, dw = _grads(
        lambda a, b, c: ops.fused_linear_cross_entropy(a, b, c, chunk_size=chunk_size), h, w, t)
    torch.testing.assert_close(loss.float(), loss_r.float(), **TOL[dtype])
    limit = 1e-4 if dtype == torch.float32 else 2e-2
    assert _rel_err(dh, dh_r) < limit
    assert _rel_err(dw, dw_r) < limit
    assert dw.dtype == w.dtype and dh.dtype == h.dtype


def test_ignore_index_full_chunk():
    torch.manual_seed(0)
    N, H, V = 512, 256, 1000
    h = torch.randn(N, H, device="cuda")
    w = torch.randn(V, H, device="cuda") * H**-0.5
    t = torch.randint(0, V, (N,), device="cuda")
    t[:128] = -100  # the whole first chunk is ignored
    loss_r, dh_r, dw_r = _grads(reference.linear_cross_entropy, h, w, t)
    loss, dh, dw = _grads(lambda a, b, c: ops.fused_linear_cross_entropy(a, b, c, chunk_size=128),
                          h, w, t)
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, loss_r, atol=1e-4, rtol=1e-4)
    assert dh[:128].abs().max().item() == 0.0
    torch.testing.assert_close(dh, dh_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dw, dw_r, atol=1e-4, rtol=1e-4)


def _peak_extra_mb(fn, h, w, t):
    h = h.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn(h, w, t).backward()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def test_peak_memory_at_most_half_of_eager():
    torch.manual_seed(0)
    N, H, V = 8192, 2048, 128256
    h = torch.randn(N, H, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(V, H, device="cuda") * H**-0.5).to(torch.bfloat16)
    t = torch.randint(0, V, (N,), device="cuda")
    eager = _peak_extra_mb(reference.linear_cross_entropy, h, w, t)
    fused = _peak_extra_mb(ops.fused_linear_cross_entropy, h, w, t)
    assert fused < 0.5 * eager, (fused, eager)


@pytest.mark.slow
def test_single_chunk_beyond_int32_offsets():
    # one chunk holding all 32768 x 128256 logits (> 2^31 elements) in a single CE-kernel
    # launch: row offsets inside the kernel must be 64-bit. Compared against default chunking
    # (whose chunks stay below 2^31 and are checked against the reference elsewhere).
    torch.manual_seed(0)
    N, H, V = 32768, 256, 128256
    assert N * V > 2**31
    h = torch.randn(N, H, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(V, H, device="cuda") * H**-0.5).to(torch.bfloat16)
    t = torch.randint(0, V, (N,), device="cuda")
    loss_1, dh_1, dw_1 = _grads(
        lambda a, b, c: ops.fused_linear_cross_entropy(a, b, c, chunk_size=N), h, w, t)
    loss_c, dh_c, dw_c = _grads(ops.fused_linear_cross_entropy, h, w, t)
    torch.testing.assert_close(loss_1, loss_c, atol=1e-3, rtol=1e-3)
    assert _rel_err(dh_1, dh_c) < 1e-2
    # the last rows live beyond element 2^31 of the logits buffer
    assert _rel_err(dh_1[-64:], dh_c[-64:]) < 1e-2
    assert _rel_err(dw_1, dw_c) < 2e-2


def test_all_targets_ignored_gives_zero_loss_and_grads():
    # PyTorch returns NaN here (0/0); we return 0 so a fully padded micro-batch is a no-op
    h = torch.randn(64, 32, device="cuda", requires_grad=True)
    w = torch.randn(100, 32, device="cuda", requires_grad=True)
    t = torch.full((64,), -100, device="cuda")
    loss = ops.fused_linear_cross_entropy(h, w, t)
    loss.backward()
    assert loss.item() == 0.0
    assert h.grad.abs().max().item() == 0.0 and w.grad.abs().max().item() == 0.0


def test_default_chunk_keeps_weight_grad_gemm_large():
    # every chunk re-reads and re-writes the whole [V, H] weight-gradient accumulator, so the
    # chunk must be large enough that this traffic does not dominate (measured on H100:
    # 128-row chunks made the dW GEMMs 10x slower than 2048-row chunks at V=128256, H=4096)
    from ftk.fused_linear_ce import default_chunk_size
    assert default_chunk_size(16384, 4096, 128256) == 2048
    assert default_chunk_size(1000, 2048, 32000) == 1024   # never larger than needed for N
    assert default_chunk_size(65536, 8192, 256000) >= 1024


def test_upstream_gradient_scales_grads():
    torch.manual_seed(0)
    h = torch.randn(256, 128, device="cuda")
    w = torch.randn(500, 128, device="cuda") * 128**-0.5
    t = torch.randint(0, 500, (256,), device="cuda")
    _, dh_r, dw_r = _grads(lambda a, b, c: 3.0 * reference.linear_cross_entropy(a, b, c), h, w, t)
    _, dh, dw = _grads(lambda a, b, c: 3.0 * ops.fused_linear_cross_entropy(a, b, c), h, w, t)
    torch.testing.assert_close(dh, dh_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dw, dw_r, atol=1e-4, rtol=1e-4)


def test_few_chunks_skip_fp32_weight_grad_accumulator():
    # with <= 4 chunks the weight gradient is accumulated directly in bf16 (cuBLAS accumulates
    # each chunk's GEMM in fp32 internally); the [V, H] fp32 buffer must not be allocated
    torch.manual_seed(0)
    N, H, V = 4096, 4096, 128256
    h = torch.randn(N, H, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(V, H, device="cuda") * H**-0.5).to(torch.bfloat16)
    t = torch.randint(0, V, (N,), device="cuda")
    fp32_accum_mb = V * H * 4 / 2**20
    assert _peak_extra_mb(ops.fused_linear_cross_entropy, h, w, t) < fp32_accum_mb


def test_works_under_torch_compile_with_fp32_accumulation():
    # >4 chunks in bf16 takes the fp32 addmm(out_dtype=...) path, which dynamo cannot trace
    torch.manual_seed(0)
    h = torch.randn(1024, 256, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(2000, 256, device="cuda") * 256**-0.5).to(torch.bfloat16)
    t = torch.randint(0, 2000, (1024,), device="cuda")
    fn = torch.compile(lambda a, b, c: ops.fused_linear_cross_entropy(a, b, c, chunk_size=100))
    _, dh, dw = _grads(fn, h, w, t)
    _, dh_r, dw_r = _grads(reference.linear_cross_entropy, h, w, t)
    assert _rel_err(dh, dh_r) < 2e-2 and _rel_err(dw, dw_r) < 2e-2
