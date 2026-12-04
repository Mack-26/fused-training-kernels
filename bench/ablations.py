"""Ablations behind the design decisions in the README, recorded to results/ablations_h100.json.

1. Fused linear-CE chunk size: the Liger-style rule (chunk ~ N*H/V rows) vs ftk's 2^28-element
   logits budget, at N=4096, H=4096, V=128256 (same shape where it was first found).
2. CUDA RMSNorm v1 (two passes over each row from global memory, dW in shared memory;
   bench/ablation_csrc/rmsnorm_v1.cu) vs the register-cached version in csrc/.

  python -m bench.ablations
"""
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

from bench.common import H100_PEAK_GBPS, bytes_rmsnorm, peak_mem_mb, time_ms, write
from ftk import env, ops
from ftk.cuda import ext

ROOT = Path(__file__).resolve().parents[1]


def liger_style_chunk(N, H, V):
    n_chunks = max(1, -(-V // H))
    c = max(1, -(-N // n_chunks))
    return 1 << (c - 1).bit_length()


def ablate_chunk(rows):
    N, H, V = 4096, 4096, 128256
    h = (torch.randn(N, H, device="cuda") * 0.5).to(torch.bfloat16).requires_grad_(True)
    w = (torch.randn(V, H, device="cuda") * H**-0.5).to(torch.bfloat16).requires_grad_(True)
    t = torch.randint(0, V, (N,), device="cuda")
    ref = F.cross_entropy((h @ w.t()).float(), t)
    for label, c in (("liger_style", liger_style_chunk(N, H, V)), ("ftk_default", None)):
        fn = lambda: torch.autograd.grad(ops.fused_linear_cross_entropy(h, w, t, chunk_size=c), [h, w])
        loss = ops.fused_linear_cross_entropy(h, w, t, chunk_size=c)
        torch.testing.assert_close(loss.float(), ref.float(), atol=2e-2, rtol=2e-2)
        from ftk.fused_linear_ce import default_chunk_size
        rows.append(dict(ablation="fused_ce_chunk_size", variant=label,
                         chunk_rows=c or default_chunk_size(N, H, V), shape=[N, H, V],
                         ms=time_ms(fn), peak_mem_mb=peak_mem_mb(fn)))


def ablate_cuda_rmsnorm(rows):
    v1 = load(name="ftk_cuda_rmsnorm_v1",
              sources=[str(ROOT / "bench/ablation_csrc/rmsnorm_v1.cu"),
                       str(ROOT / "bench/ablation_csrc/bindings_v1.cpp")],
              extra_include_paths=[str(ROOT / "csrc")],
              extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"])
    v2 = ext()
    for N in (4096, 16384):
        H = 4096
        x = torch.randn(N, H, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(H, device="cuda", dtype=torch.bfloat16)
        dy = torch.randn_like(x)
        outs = {}
        for label, e in (("v1_two_pass_smem", v1), ("v2_register_cached", v2)):
            def run(e=e):
                y, rstd = e.rmsnorm_fwd(x, w, 1e-6)
                return e.rmsnorm_bwd(dy, x, w, rstd)
            outs[label] = run()
            ms = time_ms(run)
            gbps = bytes_rmsnorm(N, H, 2, True) / ms / 1e6
            rows.append(dict(ablation="cuda_rmsnorm_fwd_bwd", variant=label, shape=[N, H],
                             ms=ms, gbps=gbps, pct_peak=100 * gbps / H100_PEAK_GBPS))
        a, b = outs.values()
        torch.testing.assert_close(a[0], b[0], atol=2e-2, rtol=2e-2)


def main():
    torch.manual_seed(0)
    rows = []
    ablate_chunk(rows)
    ablate_cuda_rmsnorm(rows)
    path = write("ablations_h100.json", {"env": env.capture(), "rows": rows})
    for r in rows:
        print(r)
    print("wrote", path)


if __name__ == "__main__":
    main()
