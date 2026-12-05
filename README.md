# fused-training-kernels

**Triton** and **CUDA C++** kernels, forward *and* backward, for the memory-bound operations of LLM training: **RMSNorm, SwiGLU, RoPE, and a chunked fused linear + cross-entropy**. They plug into a Llama-style model as drop-in `torch.autograd.Function`s.

> Built with AI coding tools (Claude Code). I designed the experiments, chose the trade-offs and verified every number on H100.

## Why I built this

I wanted to understand where training time actually goes once the big matmuls are handled by
cuBLAS, so I picked the memory-bound ops that sit between them and tried to beat what people
actually use: `torch.compile` and Liger.

What surprised me:
- RMSNorm was the interesting one, and not because of the forward. The forward is easy and
  everyone hits ~87% of bandwidth. The weight gradient is a sum over every row, and how you do
  that reduction (no atomics, fp32 partials per program, one small final sum) is the whole
  1.42x over `torch.compile`.
- The fused cross-entropy did not win. `torch.compile` is 6% faster and Liger uses less memory.
  I kept fp32 accumulation for the weight gradient on purpose and wrote down why.
- CUDA C++ lost to Triton on GPU time but won on wall time at small sizes, because Triton's
  launch overhead (~51 us vs 11 us) dominates there. I'd assumed GPU time was the whole story.

What I'd do next: get Nsight Compute access (it was blocked on the machine I used) and look at
why the CUDA SwiGLU stops at 86% of peak, and add an optional bf16 weight-gradient path to the
fused cross-entropy to see how close it can get to Liger's memory.

Every kernel is checked against PyTorch with pytest (53 tests), then benchmarked on an **NVIDIA H100 80GB HBM3** against eager PyTorch, `torch.compile` and [Liger-Kernel](https://github.com/linkedin/Liger-Kernel). Every number below comes from a file in `results/` and a script in `bench/`.

## Results (H100 80GB, bf16)

### Kernel efficiency

Llama-3-8B shapes, 16K tokens. The numbers are achieved HBM bandwidth as a percentage of the 3.35 TB/s peak, measured from GPU time (CUDA-graph replay). The best in each row is in bold.

| op | eager PyTorch | torch.compile | Liger-Kernel | Triton (this repo) | CUDA C++ (this repo) |
|---|---:|---:|---:|---:|---:|
| RMSNorm fwd+bwd (H=4096) | 5.6% | 57.6% | 68.4% | **81.6%** | 77.8% |
| SwiGLU fwd+bwd (I=14336) | 52.8% | **92.0%** | 91.8% | **92.0%** | 85.7% |
| RoPE fwd (32 q / 8 kv heads) | 8.8% | 78.6% | 86.0% | **86.2%** | – |

- **The RMSNorm backward is the standout:**
  - **1.42× faster than `torch.compile`'s generated kernel** (0.245 vs 0.348 ms GPU time) and **1.20× faster than Liger** (0.293 ms).
  - The forward is at parity: every non-eager implementation reaches 86–88%.
- **SwiGLU and RoPE** match the best existing implementations. They are simple elementwise ops, where every good kernel lands near the bandwidth roof.

### Fused linear + cross-entropy

16K tokens, H=4096, V=128,256, fwd+bwd. Times are the median of 5 interleaved rounds.

| | eager PyTorch | torch.compile | Liger-Kernel | this repo |
|---|---:|---:|---:|---:|
| time | 109.7 ms | **83.1 ms** | 95.5 ms | 88.1 ms |
| peak extra memory | 24.0 GB | 5.1 GB | **1.3 GB** | 3.6 GB |

The fused kernel uses **6.6× less memory than eager** and runs **1.25× faster**. Against the strongest baselines, it sits between them: `torch.compile` is **6% faster**, and Liger uses **less memory** because it accumulates the 128K × 4096 weight gradient in bf16. This repo accumulates it in fp32 once there are more than four chunks; that trade-off is explained below.

### End-to-end training

1.5B-parameter Llama-style model, seq 2048, one H100. tokens/s is the median of 3 runs; all spreads are ≤ 0.5%.

| | eager | eager + torch.compile | Liger-Kernel | this repo | this repo + torch.compile |
|---|---:|---:|---:|---:|---:|
| tokens/s, batch 4 | 43,370 | 60,180 | 55,209 | 59,415 | **60,518** |
| peak memory, batch 4 | 34.6 GB | 20.2 GB | **18.4 GB** | 18.8 GB | 18.8 GB |
| largest batch that fits\* | 8 | 16 | **24** | **24** | **24** |
| tokens/s at that batch | 45,243 | 65,280 | 65,568 | 64,988 | **66,656** |

\*Largest batch that fits, from the batch sizes {2, 4, 8, 12, 16, 24, 32}.

- **Against eager:** 1.37× the tokens/s at the same batch, with **46% less peak memory** and **3× the batch** in 80 GB.
- **Against `torch.compile`:** the custom kernels alone, with no compilation, reach 99% of compiled eager's throughput and fit a 1.5× larger batch. Combined with `torch.compile`, they're the fastest configuration measured: +0.6% at batch 4, +2.1% at the largest batch.
- **Against Liger:** 1.08× at batch 4, on par at the largest batch.
- **Loss parity:** 200 training steps with identical data and seed. Final loss is 6.27117 for eager, 6.27129 for the Triton kernels and 6.27121 for the CUDA kernels (`results/parity_h100.json`). The largest per-step difference is 0.046; the eager baseline does RoPE in bf16, while these kernels do it in fp32.

## Kernel design notes

### RMSNorm (Triton + CUDA C++)
- **Forward:** one program per row. The row is read once and reduced in fp32. `rstd` (1/RMS) is saved, so the backward never recomputes the reduction.
- **Backward, the hard part:** `dx` is per row, but `dweight = Σ_rows dy · x̂` reduces over *all* rows. Atomics on `dweight` would serialize thousands of blocks on the same addresses. Instead:
  - a **persistent grid** (~2 programs per SM) walks contiguous row ranges;
  - each program accumulates its slice of `dweight` in **fp32 registers** and writes one partial row;
  - the small `[grid, H]` partial buffer is summed at the end.

  There are no atomics. The bf16 weight gradient is accumulated in fp32 and rounded to bf16 once (`test_rmsnorm_weight_grad_fp32_accumulation`). This is where the 1.42× over `torch.compile` comes from.
- **CUDA version:**
  - 128-bit vectorized loads/stores (8 × bf16 per access);
  - warp-shuffle reductions with one shared-memory slot per warp;
  - **register-cached rows**: each thread holds `PACKS` packs of the row (a template parameter), so `x` and `dy` are read from HBM exactly once. The weight slice is loaded once per block, and `dweight` lives in registers.

  Going from the first two-pass, shared-memory version (kept in `bench/ablation_csrc/`) to the register version took the 16K-token fwd+bwd from **0.323 to 0.268 ms** wall time (`results/ablations_h100.json`).
- **Triton vs CUDA:** Triton has the faster GPU time at 16K tokens (0.245 vs 0.257 ms). The CUDA extension has far lower host overhead: 11 µs per fwd+bwd against Triton's 51 µs (wall time minus GPU time). At 4K tokens, the CUDA version's wall time is **2.2× lower** (0.126 vs 0.276 ms) even though its GPU time is slightly higher.

### SwiGLU (Triton + CUDA C++)
Elementwise and purely bandwidth-bound: the forward reads 2 tensors and writes 1; the backward reads 3 and writes 2. The backward **recomputes `sigmoid(gate)`** instead of saving it, which saves one `[tokens, intermediate]` activation per MLP layer. The CUDA version uses a grid-stride loop over 128-bit packs and reaches 86% of peak against Triton's 92%.

### RoPE (Triton)
- One program per token: `cos`/`sin` for that position are loaded once and applied to every head.
- The forward rotates **in place** on `q`/`k`, so no output tensor is allocated.
- The backward applies the inverse rotation (`sin → −sin`) into a fresh tensor, with no saved activations. It can't rotate in place: autograd may hand the same gradient tensor to other branches (`test_rope_backward_does_not_corrupt_shared_upstream_gradient`).
- q and k get one launch each. Autograd only permits an in-place `Function` on a *view* (q/k are views of the projection outputs) if it returns a single tensor.

### Fused linear + cross-entropy (Triton + cuBLAS)
At Llama-3's 128,256-token vocabulary, the eager path materializes `[tokens, V]` logits in bf16, then an fp32 copy, then the fp32 gradient: **24 GB at 16K tokens**. The fused version processes rows in chunks. For each chunk:
1. one GEMM produces the chunk's logits;
2. a Triton kernel computes an **online (single-pass) log-sum-exp** over the vocabulary, writes the loss, and **overwrites the logits with their gradient in place** (`softmax − onehot`, scaled by `1/n_valid`, read from device memory so there is no host sync);
3. two GEMMs consume it immediately: `grad_hidden` and `grad_weight`.

Gradients are finished during the forward pass, and the backward only scales them.

**Chunk size matters more than expected.** The first version sized chunks the way Liger-Kernel does (`chunk ≈ N·H/V` rows, 128 rows here). On the H100 that took **95.1 ms**, slower than eager. The breakdown showed why: every chunk's `grad_weight` GEMM re-reads and re-writes the whole `[V, H]` accumulator, so the many small chunks were dominated by that traffic. Sizing chunks by a fixed logits budget (2²⁸ elements, 2048 rows at V=128K) brought the same op to **21.0 ms** with half the peak memory (`results/ablations_h100.json`).

**Precision trade-off:**
- With ≤4 chunks the weight gradient accumulates directly in bf16. cuBLAS accumulates each GEMM in fp32 internally, so this adds at most ~3 extra bf16 roundings.
- Above four chunks, `addmm(..., out_dtype=float32)` accumulates in an fp32 buffer, with no temporary. That buffer is why this repo uses more memory than Liger at 16K tokens.

## Full results

Generated from `results/*.json` by `scripts/make_tables.py`. Each JSON records the GPU, driver, torch, triton, CUDA version, git commit, and whether the source tree was clean.

### Per-kernel microbenchmarks (`results/kernels_h100.json`)

- **Wall time:** `triton.testing.do_bench` (CUDA events, L2 flushed between reps, median of 200), so it includes Python and launch overhead.
- **GPU time:** the same call replayed from a CUDA graph (`do_bench_cudagraph`, median). The bandwidth numbers use GPU time, so they are unaffected by host CPU load. At 16K tokens every operand is larger than the 50 MB L2; the 4K rows can benefit from L2 residency between replays.
- **GB/s:** the minimum HBM traffic of each op (inputs read once, outputs written once; formulas in `bench/common.py`) divided by time.
- **Checks:** each implementation's outputs *and gradients* are checked against the reference before it is timed, using its own private copies of every tensor. Liger writes some gradients into its inputs.
- **Eager RoPE baseline:** the HF transformers formulation (bf16).

**rmsnorm** (bf16)

| shape | pass | impl | wall (ms) | GPU time (ms) | GB/s | % of HBM peak | GPU-time speedup vs eager |
|---|---|---|---:|---:|---:|---:|---:|
| [4096, 4096] | fwd | eager | 0.295 | 0.282 | 238 | 7.1% | 1.00x |
| [4096, 4096] | fwd | compile | 0.028 | 0.025 | 2680 | 80.0% | 11.26x |
| [4096, 4096] | fwd | triton | 0.028 | 0.025 | 2730 | **81.5%** | 11.47x |
| [4096, 4096] | fwd | cuda | 0.030 | 0.025 | 2680 | 80.0% | 11.26x |
| [4096, 4096] | fwd | liger | 0.028 | 0.025 | 2710 | 80.9% | 11.39x |
| [4096, 4096] | fwd+bwd | eager | 1.008 | 0.967 | 173 | 5.2% | 1.00x |
| [4096, 4096] | fwd+bwd | compile | 0.400 | 0.089 | 1882 | 56.2% | 10.85x |
| [4096, 4096] | fwd+bwd | triton | 0.276 | 0.072 | 2331 | **69.6%** | 13.44x |
| [4096, 4096] | fwd+bwd | cuda | 0.126 | 0.082 | 2056 | 61.4% | 11.85x |
| [4096, 4096] | fwd+bwd | liger | 0.371 | 0.083 | 2020 | 60.3% | 11.64x |
| [16384, 4096] | fwd | eager | 1.069 | 1.054 | 255 | 7.6% | 1.00x |
| [16384, 4096] | fwd | compile | 0.096 | 0.093 | 2895 | 86.4% | 11.37x |
| [16384, 4096] | fwd | triton | 0.095 | 0.091 | 2960 | **88.3%** | 11.62x |
| [16384, 4096] | fwd | cuda | 0.096 | 0.092 | 2904 | 86.7% | 11.40x |
| [16384, 4096] | fwd | liger | 0.095 | 0.091 | 2940 | 87.8% | 11.55x |
| [16384, 4096] | fwd+bwd | eager | 3.640 | 3.600 | 186 | 5.6% | 1.00x |
| [16384, 4096] | fwd+bwd | compile | 0.444 | 0.348 | 1929 | 57.6% | 10.35x |
| [16384, 4096] | fwd+bwd | triton | 0.296 | 0.245 | 2734 | **81.6%** | 14.67x |
| [16384, 4096] | fwd+bwd | cuda | 0.268 | 0.257 | 2608 | 77.8% | 13.99x |
| [16384, 4096] | fwd+bwd | liger | 0.388 | 0.293 | 2292 | 68.4% | 12.29x |

**swiglu** (bf16)

| shape | pass | impl | wall (ms) | GPU time (ms) | GB/s | % of HBM peak | GPU-time speedup vs eager |
|---|---|---|---:|---:|---:|---:|---:|
| [4096, 14336] | fwd | eager | 0.201 | 0.194 | 1814 | 54.2% | 1.00x |
| [4096, 14336] | fwd | compile | 0.121 | 0.116 | 3049 | **91.0%** | 1.68x |
| [4096, 14336] | fwd | triton | 0.121 | 0.116 | 3048 | 91.0% | 1.68x |
| [4096, 14336] | fwd | cuda | 0.125 | 0.121 | 2908 | 86.8% | 1.60x |
| [4096, 14336] | fwd | liger | 0.121 | 0.116 | 3037 | 90.7% | 1.67x |
| [4096, 14336] | fwd+bwd | eager | 0.552 | 0.540 | 1740 | 51.9% | 1.00x |
| [4096, 14336] | fwd+bwd | compile | 0.348 | 0.308 | 3047 | **91.0%** | 1.75x |
| [4096, 14336] | fwd+bwd | triton | 0.315 | 0.309 | 3044 | 90.9% | 1.75x |
| [4096, 14336] | fwd+bwd | cuda | 0.327 | 0.325 | 2888 | 86.2% | 1.66x |
| [4096, 14336] | fwd+bwd | liger | 0.316 | 0.311 | 3022 | 90.2% | 1.74x |
| [16384, 14336] | fwd | eager | 0.770 | 0.763 | 1847 | 55.1% | 1.00x |
| [16384, 14336] | fwd | compile | 0.460 | 0.455 | 3099 | 92.5% | 1.68x |
| [16384, 14336] | fwd | triton | 0.459 | 0.455 | 3099 | **92.5%** | 1.68x |
| [16384, 14336] | fwd | cuda | 0.485 | 0.489 | 2881 | 86.0% | 1.56x |
| [16384, 14336] | fwd | liger | 0.461 | 0.456 | 3090 | 92.3% | 1.67x |
| [16384, 14336] | fwd+bwd | eager | 2.137 | 2.125 | 1769 | 52.8% | 1.00x |
| [16384, 14336] | fwd+bwd | compile | 1.225 | 1.219 | 3083 | **92.0%** | 1.74x |
| [16384, 14336] | fwd+bwd | triton | 1.226 | 1.220 | 3081 | 92.0% | 1.74x |
| [16384, 14336] | fwd+bwd | cuda | 1.291 | 1.309 | 2872 | 85.7% | 1.62x |
| [16384, 14336] | fwd+bwd | liger | 1.227 | 1.222 | 3075 | 91.8% | 1.74x |

**rope** (bf16)

| shape | pass | impl | wall (ms) | GPU time (ms) | GB/s | % of HBM peak | GPU-time speedup vs eager |
|---|---|---|---:|---:|---:|---:|---:|
| [2, 2048, 32, 8, 128] | fwd | eager | 0.322 | 0.300 | 280 | 8.4% | 1.00x |
| [2, 2048, 32, 8, 128] | fwd | compile | 0.042 | 0.035 | 2379 | 71.0% | 8.50x |
| [2, 2048, 32, 8, 128] | fwd | triton | 0.037 | 0.031 | 2742 | 81.8% | 9.80x |
| [2, 2048, 32, 8, 128] | fwd | liger | 0.035 | 0.027 | 3098 | **92.5%** | 11.07x |
| [8, 2048, 32, 8, 128] | fwd | eager | 1.157 | 1.133 | 296 | 8.8% | 1.00x |
| [8, 2048, 32, 8, 128] | fwd | compile | 0.134 | 0.127 | 2635 | 78.6% | 8.90x |
| [8, 2048, 32, 8, 128] | fwd | triton | 0.121 | 0.116 | 2889 | **86.2%** | 9.75x |
| [8, 2048, 32, 8, 128] | fwd | liger | 0.120 | 0.116 | 2882 | 86.0% | 9.73x |

**fused linear + cross-entropy** (bf16, fwd+bwd, H=4096, V=128256)

| tokens | impl | time (ms, median of 5 interleaved) | range | peak extra memory (MB) | memory vs eager |
|---:|---|---:|---:|---:|---:|
| 4096 | eager | 26.68 | 26.3–27.0 | 6012 | 1.00x |
| 4096 | compile | 21.01 | 20.7–21.2 | 2036 | 0.34x |
| 4096 | triton | 21.98 | 21.8–22.1 | 1535 | 0.26x |
| 4096 | liger | 60.10 | 60.1–60.2 | 1065 | 0.18x |
| 16384 | eager | 109.66 | 108.1–112.7 | 24048 | 1.00x |
| 16384 | compile | 83.08 | 82.7–83.6 | 5138 | 0.21x |
| 16384 | triton | 88.06 | 87.8–88.5 | 3635 | 0.15x |
| 16384 | liger | 95.50 | 94.7–96.3 | 1255 | 0.05x |

### End-to-end training (`results/train_h100.json`)

- **Model:** 1.5B-parameter Llama-style model (hidden 2048, 16 layers, 32 heads / 8 KV heads, MLP 8192, vocab 128,256).
- **Recipe:** bf16 parameters, fused AdamW, SDPA attention for every variant.
- **Timing:** 5 warm-up + 20 timed steps. Each configuration runs 3 times, each in a fresh process.

| kernels | torch.compile | batch x seq | tokens/s (median of 3) | range | step (ms) | peak mem (GB) |
|---|---|---|---:|---:|---:|---:|
| **same batch** | | | | | | |
| eager | False | 4 x 2048 | 43,370 | 43,325–43,415 | 189 | 34.6 |
| eager | True | 4 x 2048 | 60,180 | 60,164–60,333 | 136 | 20.2 |
| liger | False | 4 x 2048 | 55,209 | 55,007–55,310 | 148 | 18.4 |
| ours | False | 4 x 2048 | 59,415 | 59,350–59,420 | 138 | 18.8 |
| ours | True | 4 x 2048 | 60,518 | 60,498–60,576 | 135 | 18.8 |
| ours_cuda | False | 4 x 2048 | 58,476 | 58,464–58,723 | 140 | 18.8 |
| **largest batch that fits** | | | | | | |
| eager | False | 8 x 2048 | 45,243 | 45,207–45,304 | 362 | 60.8 |
| eager | True | 16 x 2048 | 65,280 | 65,237–65,327 | 502 | 54.1 |
| liger | False | 24 x 2048 | 65,568 | 65,465–65,625 | 750 | 65.5 |
| ours | False | 24 x 2048 | 64,988 | 64,824–65,155 | 756 | 66.6 |
| ours | True | 24 x 2048 | 66,656 | 66,647–66,692 | 737 | 66.6 |
| ours_cuda | False | 24 x 2048 | 64,515 | 64,430–64,562 | 762 | 66.6 |

### Ablations (`results/ablations_h100.json`)

Wall time. "v1" is the first CUDA RMSNorm (`bench/ablation_csrc/rmsnorm_v1.cu`).

| ablation | variant | shape | time (ms) | % of HBM peak | peak extra mem (MB) |
|---|---|---|---:|---:|---:|
| fused_ce_chunk_size | liger_style (128 rows/chunk) | [4096, 4096, 128256] | 95.109 | – | 3070 |
| fused_ce_chunk_size | ftk_default (2048 rows/chunk) | [4096, 4096, 128256] | 20.399 | – | 1535 |
| cuda_rmsnorm_fwd_bwd | v1_two_pass_smem | [4096, 4096] | 0.106 | 47.4% | – |
| cuda_rmsnorm_fwd_bwd | v2_register_cached | [4096, 4096] | 0.093 | 54.1% | – |
| cuda_rmsnorm_fwd_bwd | v1_two_pass_smem | [16384, 4096] | 0.324 | 61.8% | – |
| cuda_rmsnorm_fwd_bwd | v2_register_cached | [16384, 4096] | 0.268 | 74.6% | – |

## Layout

```
ftk/
  ops.py                 autograd Functions: rmsnorm, swiglu, apply_rope, fused_linear_cross_entropy
  triton/                Triton kernels (rmsnorm, swiglu, rope, cross_entropy)
  cuda/__init__.py       JIT build of csrc/ via torch.utils.cpp_extension
  fused_linear_ce.py     chunked linear + CE driver (cuBLAS GEMMs + Triton CE kernel)
  model.py               Llama-style model with swappable kernel sets
  reference.py           plain-PyTorch oracles and the eager baselines
csrc/                    CUDA C++: rmsnorm.cu, swiglu.cu, common.cuh (128-bit packs, block reductions)
tests/                   pytest: outputs + gradients vs reference, fp32/bf16, edge cases
bench/                   microbenchmarks, training benchmark, ablations, Nsight Compute script
results/                 raw JSON from the H100 runs
```

## Usage

```python
from ftk import ops
y = ops.rmsnorm(x, weight, eps=1e-6, backend="triton")       # or backend="cuda"
h = ops.swiglu(gate, up, backend="cuda")
q, k = ops.apply_rope(q, k, cos, sin)                          # in place, [B, S, H, D]
loss = ops.fused_linear_cross_entropy(hidden, lm_head.weight, labels)  # never builds [N, V] logits
```

## Reproduce

```bash
export FTK_ROOT=/path/with/space     # optional, defaults to $HOME
bash scripts/setup_env.sh           # venv: torch 2.9.1+cu128, triton 3.5.1, liger-kernel (baseline only)
source scripts/env.sh               # CUDA_HOME (12.x), caches, TORCH_CUDA_ARCH_LIST=9.0
pytest -m "slow or not slow"        # 53 tests
python -m bench.bench_kernels       # -> results/kernels_h100.json
python -m bench.bench_train         # -> results/train_h100.json  (or --variant ours:0 per GPU, then --merge)
python -m bench.bench_train --parity 200
python -m bench.ablations
python scripts/make_tables.py
```

Requires an NVIDIA GPU, a CUDA 12.x toolkit for the C++ extension, and Python 3.10+. All results above are from one H100 80GB HBM3 (SXM).

## Tests

Every kernel is checked against `ftk/reference.py` for both outputs and gradients, in fp32 and bf16. The cases include:
- non-power-of-two hidden sizes (3000), a single row, and zero rows
- non-contiguous inputs (transposed views, the two halves of a fused gate/up projection)
- RoPE on `.view()`s of projection outputs, with GQA and a shared upstream gradient
- fp32 accumulation of the bf16 RMSNorm weight gradient over 16K rows
- `ignore_index` rows, a whole ignored chunk, and all targets ignored (returns 0, where PyTorch returns NaN)
- upstream-gradient scaling, and cross-entropy under `torch.compile`
- peak memory under half of eager's
- a single 32K × 128K-logit chunk (> 2³¹ elements in one kernel launch). The test fails with an illegal memory access if the kernel's row offsets are made 32-bit.
- full-model loss and gradient parity against eager, for both the Triton and CUDA kernel sets

## Limitations

- **Scope:** single GPU, one model size, one sequence length. No multi-GPU, FP8 or attention kernels (attention uses PyTorch SDPA).
- **Training recipe:** pure bf16 (bf16 parameters and AdamW states), the same for every variant. This repo doesn't test mixed precision with fp32 master weights.
- **Fused cross-entropy:**
  - It is a training op: it computes gradients during the forward pass, even under `no_grad`.
  - It doesn't support a second backward through the same graph.
  - `torch.compile` treats it as an opaque call (a graph break).
  - A target outside `[0, V)` that isn't `ignore_index` isn't detected.
- **CUDA RMSNorm:** needs the weight dtype to match the activations.
- **RoPE:** needs `head_dim/2` to be a power of two.
- **No Nsight Compute numbers:** the H100 machine used denies GPU performance counters to non-admin users (`ERR_NVGPUCTRPERM`), so `bench/ncu_profile.sh` has no committed results.
- **Batch-size sweep:** coarse, {2, 4, 8, 12, 16, 24, 32}.

## License

MIT
