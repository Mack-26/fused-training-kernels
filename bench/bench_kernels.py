"""Per-kernel microbenchmarks: eager PyTorch vs torch.compile vs ftk (Triton / CUDA) vs Liger.

Every implementation is checked against the reference before it is timed.
Usage:  python -m bench.bench_kernels  [--quick]
"""
import argparse

import torch
import torch.nn.functional as F

from bench.common import (H100_PEAK_GBPS, bytes_rmsnorm, bytes_rope, bytes_swiglu, graph_ms,
                          peak_mem_mb, time_ms, write)
from ftk import env, ops, reference

DT = torch.bfloat16
CE_ROUNDS = 5
B = 2  # bytes per bf16 element


def _liger():
    try:
        from liger_kernel.transformers import functional as lf
        return lf
    except Exception:
        return None


def _own(*ts):
    """Private copies for one implementation: Liger overwrites dy (RMSNorm, in_place=True) and
    its SwiGLU backward writes gradients into the saved inputs, so nothing may be shared."""
    return tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in ts)


def _fwd_bwd(fn, inputs, dy):
    def run():
        y = fn(*inputs)
        torch.autograd.grad(y, [t for t in inputs if t.requires_grad], dy)
    return run


def _check(name, out, ref, atol=3e-2, rtol=3e-2):
    torch.testing.assert_close(out.float(), ref.float(), atol=atol, rtol=rtol,
                               msg=lambda m: f"{name}: {m}")


def _check_grads(name, fn, ref_fn, inputs, dy, tol=3e-2):
    """Relative-error check of every input gradient against the reference, before timing.
    Uses private copies of all tensors, so in-place implementations can't corrupt them."""
    ins, ref_in = _own(*inputs), _own(*inputs)
    g_dy = None if dy is None else dy.clone()
    r_dy = None if dy is None else dy.clone()
    got = torch.autograd.grad(fn(*ins), [t for t in ins if t.requires_grad], g_dy)
    want = torch.autograd.grad(ref_fn(*ref_in), [t for t in ref_in if t.requires_grad], r_dy)
    for i, (a, b) in enumerate(zip(got, want)):
        rel = ((a.float() - b.float()).norm() / b.float().norm()).item()
        assert rel < tol, f"{name}: grad {i} rel err {rel:.3e}"


def _bw_row(op, pass_, shape, impl, run, nbytes):
    ms, gms = time_ms(run), graph_ms(run)
    t = gms if gms is not None else ms
    gbps = nbytes / t / 1e6
    return dict(op=op, pass_=pass_, shape=shape, dtype="bf16", impl=impl, ms=ms, graph_ms=gms,
                gbps=gbps, pct_peak=100 * gbps / H100_PEAK_GBPS)


def bench_rmsnorm(rows, lf, tokens_list, H=4096):
    impls = {
        "eager": reference.rmsnorm,
        "compile": torch.compile(reference.rmsnorm),
        "triton": lambda x, w: ops.rmsnorm(x, w, 1e-6, backend="triton"),
        "cuda": lambda x, w: ops.rmsnorm(x, w, 1e-6, backend="cuda"),
    }
    if lf:
        impls["liger"] = lambda x, w: lf.liger_rms_norm(x, w, 1e-6)
    for N in tokens_list:
        x = torch.randn(N, H, device="cuda", dtype=DT, requires_grad=True)
        w = torch.randn(H, device="cuda", dtype=DT, requires_grad=True)
        dy = torch.randn(N, H, device="cuda", dtype=DT)
        ref = reference.rmsnorm(x, w)
        for name, fn in impls.items():
            _check(f"rmsnorm/{name}", fn(*_own(x, w)), ref)
            _check_grads(f"rmsnorm/{name}", fn, reference.rmsnorm, (x, w), dy)
            xi, wi, dyi = _own(x, w, dy)
            for bwd in (False, True):
                run = _fwd_bwd(fn, (xi, wi), dyi) if bwd else (lambda: fn(xi, wi))
                rows.append(_bw_row("rmsnorm", "fwd+bwd" if bwd else "fwd", [N, H], name, run,
                                    bytes_rmsnorm(N, H, B, bwd)))


def bench_swiglu(rows, lf, tokens_list, I=14336):
    impls = {
        "eager": lambda g, u: F.silu(g) * u,
        "compile": torch.compile(lambda g, u: F.silu(g) * u),
        "triton": lambda g, u: ops.swiglu(g, u, backend="triton"),
        "cuda": lambda g, u: ops.swiglu(g, u, backend="cuda"),
    }
    if lf:
        impls["liger"] = lf.liger_swiglu
    for N in tokens_list:
        g = torch.randn(N, I, device="cuda", dtype=DT, requires_grad=True)
        u = torch.randn(N, I, device="cuda", dtype=DT, requires_grad=True)
        dy = torch.randn(N, I, device="cuda", dtype=DT)
        ref = reference.swiglu(g, u)
        for name, fn in impls.items():
            _check(f"swiglu/{name}", fn(*_own(g, u)), ref)
            _check_grads(f"swiglu/{name}", fn, reference.swiglu, (g, u), dy)
            gi, ui, dyi = _own(g, u, dy)
            for bwd in (False, True):
                run = _fwd_bwd(fn, (gi, ui), dyi) if bwd else (lambda: fn(gi, ui))
                rows.append(_bw_row("swiglu", "fwd+bwd" if bwd else "fwd", [N, I], name, run,
                                    bytes_swiglu(N * I, B, bwd)))


def bench_rope(rows, lf, tokens_list, Hq=32, Hk=8, D=128, S=2048):
    for N in tokens_list:
        Bsz = max(1, N // S)
        q = torch.randn(Bsz, S, Hq, D, device="cuda", dtype=DT)
        k = torch.randn(Bsz, S, Hk, D, device="cuda", dtype=DT)
        inv = 1.0 / (10000 ** (torch.arange(0, D, 2, device="cuda").float() / D))
        ang = torch.arange(S, device="cuda").float()[:, None] * inv
        cos, sin = ang.cos(), ang.sin()
        rq, rk = reference.apply_rope(q, k, cos, sin)
        impls = {
            "eager": lambda: reference.apply_rope_hf(q, k, cos, sin),
            "compile": (lambda f: lambda: f(q, k, cos, sin))(torch.compile(reference.apply_rope_hf)),
            # in place: applying it repeatedly keeps rotating the same buffers, which costs the
            # same memory traffic as a fresh application
            "triton": lambda: ops.apply_rope(q2, k2, cos, sin),
        }
        if lf:
            c2 = torch.cat([cos, cos], -1)[None].to(DT)
            s2 = torch.cat([sin, sin], -1)[None].to(DT)
            # [B, H, S, D] views of the [B, S, H, D] tensors, exactly as a model passes them
            qt, kt = q.clone().transpose(1, 2), k.clone().transpose(1, 2)
            impls["liger"] = lambda: lf.liger_rope(qt, kt, c2, s2)
        q2, k2 = q.clone(), k.clone()
        oq, ok = ops.apply_rope(q2.clone(), k2.clone(), cos, sin)
        _check("rope/triton", oq, rq)
        _check("rope/triton-k", ok, rk)
        oq, _ = impls["eager"]()
        _check("rope/eager", oq, rq)
        oq, _ = impls["compile"]()
        _check("rope/compile", oq, rq)
        if lf:
            oq, _ = lf.liger_rope(q.clone().transpose(1, 2), k.clone().transpose(1, 2), c2, s2)
            _check("rope/liger", oq.transpose(1, 2), rq)
        for name, fn in impls.items():
            rows.append(_bw_row("rope", "fwd", [Bsz, S, Hq, Hk, D], name, fn,
                                bytes_rope(q.numel(), k.numel(), B)))


def bench_fused_ce(rows, lf, tokens_list, H=4096, V=128256):
    def eager(h, w, t):
        return F.cross_entropy((h @ w.t()).float(), t)

    impls = {
        "eager": eager,
        "compile": torch.compile(eager),
        "triton": ops.fused_linear_cross_entropy,
    }
    if lf:
        impls["liger"] = lf.liger_fused_linear_cross_entropy
    for N in tokens_list:
        h = (torch.randn(N, H, device="cuda") * 0.5).to(DT).requires_grad_(True)
        w = (torch.randn(V, H, device="cuda") * H**-0.5).to(DT).requires_grad_(True)
        t = torch.randint(0, V, (N,), device="cuda")
        ref = eager(h, w, t)
        runs, mems = {}, {}
        for name, fn in impls.items():
            _check(f"fused_ce/{name}", fn(*_own(h, w), t), ref, atol=2e-2, rtol=2e-2)
            _check_grads(f"fused_ce/{name}", lambda a, b, fn=fn: fn(a, b, t),
                         lambda a, b: eager(a, b, t), (h, w), None)
            hi, wi = _own(h, w)

            def run(fn=fn, hi=hi, wi=wi):
                loss = fn(hi, wi, t)
                torch.autograd.grad(loss, [hi, wi])

            runs[name] = run
            mems[name] = peak_mem_mb(run)
        # GEMM-bound and drift-prone: interleave implementations over rounds, report median
        times = {name: [] for name in impls}
        for _ in range(CE_ROUNDS):
            for name, run in runs.items():
                times[name].append(time_ms(run))
        for name, ts in times.items():
            ts = sorted(ts)
            rows.append(dict(op="linear_cross_entropy", pass_="fwd+bwd", shape=[N, H, V],
                             dtype="bf16", impl=name, ms=ts[len(ts) // 2], ms_min=ts[0],
                             ms_max=ts[-1], rounds=len(ts), peak_mem_mb=mems[name]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="kernels_h100.json")
    args = ap.parse_args()
    torch.manual_seed(0)
    lf = _liger()
    tokens = [4096] if args.quick else [4096, 16384]
    rows = []
    for fn in (bench_rmsnorm, bench_swiglu, bench_rope, bench_fused_ce):
        fn(rows, lf, tokens)
        print(f"done {fn.__name__}", flush=True)
    for r in rows:
        r["pass"] = r.pop("pass_")
    path = write(args.out, {"env": env.capture(), "rows": rows})
    for r in rows:
        extra = (f"gpu {r['graph_ms'] or float('nan'):7.3f} ms {r['gbps']:7.0f} GB/s "
                 f"{r['pct_peak']:5.1f}%") if "gbps" in r else \
            f"[{r['ms_min']:.2f}-{r['ms_max']:.2f}] peak {r['peak_mem_mb']:8.0f} MB"
        print(f"{r['op']:22s} {r['pass']:8s} {str(r['shape']):26s} {r['impl']:8s} "
              f"{r['ms']:8.3f} ms  {extra}")
    print("wrote", path)


if __name__ == "__main__":
    main()
