# fused-training-kernels

Hand-written **Triton** and **CUDA C++** kernels, forward *and* backward, for the memory-bound operations of LLM training: **RMSNorm, SwiGLU, RoPE, and a chunked fused linear + cross-entropy**. Every kernel is checked against PyTorch with pytest, then benchmarked on an **NVIDIA H100 80GB HBM3** against eager PyTorch, `torch.compile` and [Liger-Kernel](https://github.com/linkedin/Liger-Kernel).

They plug into a 1.5B-parameter Llama-style model as drop-in `torch.autograd.Function`s.

## Headline results (H100 80GB, bf16)

**End-to-end training, 1.5B Llama-style model, seq 2048, single H100:**

| | eager PyTorch | torch.compile | Liger-Kernel | **this repo** |
|---|---:|---:|---:|---:|
| tokens/s, batch 4 | 42,351 | 56,758 | 55,071 | **59,589** |
| peak memory, batch 4 | 34.6 GB | 20.2 GB | 18.4 GB | **18.8 GB** |
| largest batch that fits (of 2,4,8,12,16,24,32) | 8 | 16 | 24 | **24** |
| tokens/s at that batch | 44,232 | 60,924 | 65,635 | **65,244** |

- **1.41× the training throughput of eager PyTorch** at the same batch, with **46% less peak memory**, and **3× the batch size** fits in 80 GB.
- **1.05× `torch.compile`** and **1.08× Liger-Kernel** at the same batch. At the largest batch, it's 1.07× `torch.compile` and on par with Liger.
- **Loss parity:** 200 training steps with identical data and seed. Eager and these kernels end at 6.27162 vs 6.27133, a maximum per-step |Δ| of 0.008 (`results/parity_h100.json`).

**Per-kernel, Llama-3-8B shapes, 16K tokens, fwd+bwd** (achieved bandwidth as % of the 3.35 TB/s HBM3 peak):

| op | eager | torch.compile | Liger | **Triton (this repo)** | **CUDA C++ (this repo)** |
|---|---:|---:|---:|---:|---:|
| RMSNorm (H=4096) | 5.5% | 56.4% | 66.5% | **78.3%** (14.2× eager) | 75.1% |
| SwiGLU (I=14336) | 52.5% | 91.6% | 91.4% | **91.5%** | 86.8% |
| RoPE fwd (32q/8kv heads) | 6.0% | 77.0% | 28.2% | **81.6%** | – |

| fused linear + CE (16K tokens, V=128256) | eager | torch.compile | Liger | **this repo** |
|---|---:|---:|---:|---:|
| time (fwd+bwd) | 111.6 ms | **78.4 ms** | 96.0 ms | 85.1 ms |
| peak extra memory | 24.0 GB | 5.1 GB | **1.3 GB** | 3.6 GB |

These numbers include the places this repo loses, kept on purpose:
- `torch.compile` is 8% faster on fused cross-entropy.
- Liger uses less memory there, because it accumulates the 128K × 4096 weight gradient in bf16. This repo accumulates in fp32 once there are more than four chunks.
- The hand-written CUDA kernels trail Triton slightly at large shapes. At small shapes the CUDA RMSNorm is **2.1× faster** than the Triton one (0.096 vs 0.203 ms at 4K tokens), because Triton's Python launch overhead dominates there.

## Kernel design notes

### RMSNorm (Triton + CUDA C++)
- **Forward:** one program/block per row. The row is read once, reduced in fp32, and `rstd` (1/RMS) is stored so the backward never recomputes the reduction.
- **Backward, the hard part:** `dx` is per-row, but `dweight = Σ_rows dy · x̂` reduces over *all* rows. Atomics on `dweight` would serialize thousands of blocks on the same addresses. Instead, a **persistent grid** (~2 programs per SM) walks contiguous row ranges, accumulates its slice of `dweight` in **fp32 registers**, and writes one partial row; the small `[grid, H]` partial buffer is summed at the end. There are no atomics, and the bf16 weight gradient keeps fp32 accuracy (`test_rmsnorm_weight_grad_fp32_accumulation`).
- **CUDA version:** 128-bit vectorized loads/stores (`ld.global.v4`, 8 × bf16 per load), warp-shuffle reductions with one shared-memory slot per warp, and **register-cached rows**: each thread holds `PACKS` packs of the row (a compile-time template parameter), so `x` and `dy` are read from HBM exactly once. The weight slice is loaded once per block and `dweight` lives in registers. Going from a two-pass, shared-memory version to the register version took the 16K-token fwd+bwd from **321 µs to 268 µs** (62% → 75% of HBM peak).

### SwiGLU (Triton + CUDA C++)
Elementwise and purely bandwidth-bound: the forward reads 2 tensors and writes 1; the backward reads 3 and writes 2. The backward **recomputes `sigmoid(gate)`** instead of saving it, which saves one `[tokens, intermediate]` activation per MLP layer. The CUDA version uses a grid-stride loop over 128-bit packs.

### RoPE (Triton, in place)
One program per token: `cos`/`sin` for that position are loaded once and applied to every head. The rotation runs **in place** on `q`/`k`, so no output tensor is allocated, and the backward is the inverse rotation (`sin → −sin`) applied in place to the gradient, with no saved activations. Autograd only permits an in-place `Function` on a *view* (q/k are views of the projection outputs) if it returns a single tensor, so q and k get one launch each; `test_rope_on_views_of_projection_outputs` pins this.

### Fused linear + cross-entropy (Triton + cuBLAS)
At Llama-3's 128,256-token vocabulary, the eager path materializes `[tokens, V]` logits in bf16, then an fp32 copy, then the fp32 gradient: about **24 GB at 16K tokens**. The fused version processes rows in chunks. For each chunk:
1. one GEMM produces the chunk's logits,
2. a Triton kernel does an **online (single-pass) log-sum-exp** over the vocabulary, writes the loss, and **overwrites the logits with their gradient in place** (`softmax − onehot`, scaled by `1/n_valid`, read from device memory so there is no host sync),
3. two GEMMs consume it immediately: `grad_hidden` and `grad_weight`.

Gradients are therefore finished during the forward pass, and the backward only scales them.

**What profiling changed:** the first version sized chunks the way Liger-Kernel does (`chunk ≈ N·H/V` rows, 128 rows here). On the H100 that was **3.7× slower than eager**. The breakdown showed why: every chunk's `grad_weight` GEMM re-reads and re-writes the whole `[V, H]` accumulator (2 GB in fp32), so 32 chunks spent 66 ms on that read-modify-write traffic alone. Sizing chunks by a fixed logits budget (2²⁸ elements, 2048 rows at V=128K) cut the op from **95 ms to 21 ms**. With ≤4 chunks the weight gradient accumulates directly in bf16 (cuBLAS still accumulates each GEMM in fp32 internally), which avoids a 2 GB fp32 buffer; above that, an `addmm(..., out_dtype=float32)` accumulates in fp32 with no temporary.

## Full results

Generated from `results/*.json` by `scripts/make_tables.py`. Each JSON records the GPU, driver, torch, triton, CUDA version and git commit.

### Per-kernel microbenchmarks (`results/kernels_h100.json`)

Timing: `triton.testing.do_bench` (CUDA events, L2 flushed, median of 200 reps). GB/s uses the minimum HBM traffic of each op (inputs read once, outputs written once; formulas in `bench/common.py`). Every implementation's output is checked against the reference before it is timed.

**rmsnorm** (bf16)

| shape | pass | impl | time (ms) | GB/s | % of HBM peak | speedup vs eager |
|---|---|---|---:|---:|---:|---:|
| [4096, 4096] | fwd | eager | 0.295 | 227 | 6.8% | 1.00x |
| [4096, 4096] | fwd | compile | 0.029 | 2318 | 69.2% | 10.20x |
| [4096, 4096] | fwd | triton | 0.028 | 2357 | 70.3% | 10.37x |
| [4096, 4096] | fwd | cuda | 0.030 | 2267 | 67.7% | 9.98x |
| [4096, 4096] | fwd | liger | 0.029 | 2323 | 69.3% | 10.22x |
| [4096, 4096] | fwd+bwd | eager | 1.003 | 167 | 5.0% | 1.00x |
| [4096, 4096] | fwd+bwd | compile | 0.336 | 499 | 14.9% | 2.98x |
| [4096, 4096] | fwd+bwd | triton | 0.203 | 828 | 24.7% | 4.95x |
| [4096, 4096] | fwd+bwd | cuda | 0.096 | 1739 | 51.9% | 10.39x |
| [4096, 4096] | fwd+bwd | liger | 0.285 | 588 | 17.5% | 3.51x |
| [16384, 4096] | fwd | eager | 1.070 | 251 | 7.5% | 1.00x |
| [16384, 4096] | fwd | compile | 0.097 | 2766 | 82.6% | 11.03x |
| [16384, 4096] | fwd | triton | 0.096 | 2806 | 83.8% | 11.18x |
| [16384, 4096] | fwd | cuda | 0.097 | 2759 | 82.3% | 11.00x |
| [16384, 4096] | fwd | liger | 0.095 | 2815 | 84.0% | 11.22x |
| [16384, 4096] | fwd+bwd | eager | 3.638 | 184 | 5.5% | 1.00x |
| [16384, 4096] | fwd+bwd | compile | 0.355 | 1890 | 56.4% | 10.24x |
| [16384, 4096] | fwd+bwd | triton | 0.256 | 2624 | 78.3% | 14.22x |
| [16384, 4096] | fwd+bwd | cuda | 0.267 | 2514 | 75.1% | 13.63x |
| [16384, 4096] | fwd+bwd | liger | 0.301 | 2227 | 66.5% | 12.07x |

**swiglu** (bf16)

| shape | pass | impl | time (ms) | GB/s | % of HBM peak | speedup vs eager |
|---|---|---|---:|---:|---:|---:|
| [4096, 14336] | fwd | eager | 0.201 | 1751 | 52.3% | 1.00x |
| [4096, 14336] | fwd | compile | 0.121 | 2916 | 87.0% | 1.66x |
| [4096, 14336] | fwd | triton | 0.121 | 2907 | 86.8% | 1.66x |
| [4096, 14336] | fwd | cuda | 0.126 | 2787 | 83.2% | 1.59x |
| [4096, 14336] | fwd | liger | 0.121 | 2903 | 86.7% | 1.66x |
| [4096, 14336] | fwd+bwd | eager | 0.552 | 1702 | 50.8% | 1.00x |
| [4096, 14336] | fwd+bwd | compile | 0.314 | 2990 | 89.3% | 1.76x |
| [4096, 14336] | fwd+bwd | triton | 0.314 | 2987 | 89.2% | 1.76x |
| [4096, 14336] | fwd+bwd | cuda | 0.329 | 2857 | 85.3% | 1.68x |
| [4096, 14336] | fwd+bwd | liger | 0.316 | 2972 | 88.7% | 1.75x |
| [16384, 14336] | fwd | eager | 0.770 | 1829 | 54.6% | 1.00x |
| [16384, 14336] | fwd | compile | 0.460 | 3060 | 91.4% | 1.67x |
| [16384, 14336] | fwd | triton | 0.461 | 3060 | 91.4% | 1.67x |
| [16384, 14336] | fwd | cuda | 0.485 | 2905 | 86.7% | 1.59x |
| [16384, 14336] | fwd | liger | 0.461 | 3055 | 91.2% | 1.67x |
| [16384, 14336] | fwd+bwd | eager | 2.137 | 1759 | 52.5% | 1.00x |
| [16384, 14336] | fwd+bwd | compile | 1.225 | 3068 | 91.6% | 1.74x |
| [16384, 14336] | fwd+bwd | triton | 1.226 | 3066 | 91.5% | 1.74x |
| [16384, 14336] | fwd+bwd | cuda | 1.292 | 2909 | 86.8% | 1.65x |
| [16384, 14336] | fwd+bwd | liger | 1.227 | 3062 | 91.4% | 1.74x |

**rope** (bf16)

| shape | pass | impl | time (ms) | GB/s | % of HBM peak | speedup vs eager |
|---|---|---|---:|---:|---:|---:|
| [2, 2048, 32, 8, 128] | fwd | eager | 0.457 | 184 | 5.5% | 1.00x |
| [2, 2048, 32, 8, 128] | fwd | compile | 0.040 | 2099 | 62.7% | 11.43x |
| [2, 2048, 32, 8, 128] | fwd | triton | 0.038 | 2225 | 66.4% | 12.12x |
| [2, 2048, 32, 8, 128] | fwd | liger | 0.095 | 881 | 26.3% | 4.80x |
| [8, 2048, 32, 8, 128] | fwd | eager | 1.681 | 200 | 6.0% | 1.00x |
| [8, 2048, 32, 8, 128] | fwd | compile | 0.130 | 2578 | 77.0% | 12.92x |
| [8, 2048, 32, 8, 128] | fwd | triton | 0.123 | 2735 | 81.6% | 13.71x |
| [8, 2048, 32, 8, 128] | fwd | liger | 0.356 | 943 | 28.2% | 4.73x |

**fused linear + cross-entropy** (bf16, fwd+bwd, H=4096, V=128256)

| tokens | impl | time (ms) | peak extra memory (MB) | memory vs eager |
|---:|---|---:|---:|---:|
| 4096 | eager | 25.66 | 6012 | 1.00x |
| 4096 | compile | 19.04 | 2036 | 0.34x |
| 4096 | triton | 20.78 | 1535 | 0.26x |
| 4096 | liger | 59.96 | 1065 | 0.18x |
| 16384 | eager | 111.61 | 24048 | 1.00x |
| 16384 | compile | 78.36 | 5138 | 0.21x |
| 16384 | triton | 85.08 | 3635 | 0.15x |
| 16384 | liger | 96.04 | 1255 | 0.05x |

### End-to-end training (`results/train_h100.json`)

1.5B-parameter Llama-style model (hidden 2048, 16 layers, 32 heads / 8 KV heads, MLP 8192, vocab 128256), bf16 parameters, fused AdamW, SDPA attention for all variants, 5 warm-up + 20 timed steps. Each measurement runs in its own process.

| kernels | torch.compile | batch x seq | tokens/s | step (ms) | peak mem (GB) |
|---|---|---|---:|---:|---:|
| **same batch** | | | | | |
| eager | False | 4 x 2048 | 42,351 | 193 | 34.6 |
| eager | True | 4 x 2048 | 56,758 | 144 | 20.2 |
| liger | False | 4 x 2048 | 55,071 | 149 | 18.4 |
| ours | False | 4 x 2048 | 59,589 | 137 | 18.8 |
| ours | True | 4 x 2048 | 59,493 | 138 | 18.8 |
| ours_cuda | False | 4 x 2048 | 58,912 | 139 | 18.8 |
| **largest batch that fits** | | | | | |
| eager | False | 8 x 2048 | 44,232 | 370 | 60.8 |
| eager | True | 16 x 2048 | 60,924 | 538 | 54.1 |
| liger | False | 24 x 2048 | 65,635 | 749 | 65.5 |
| ours | False | 24 x 2048 | 65,244 | 753 | 66.6 |
| ours | True | 24 x 2048 | 65,550 | 750 | 66.6 |
| ours_cuda | False | 24 x 2048 | 64,437 | 763 | 66.6 |

## Layout

```
ftk/
  ops.py                 autograd Functions: rmsnorm, swiglu, apply_rope, fused_linear_cross_entropy
  triton/                Triton kernels (rmsnorm, swiglu, rope, cross_entropy)
  cuda/__init__.py       JIT build of csrc/ via torch.utils.cpp_extension
  fused_linear_ce.py     chunked linear + CE driver (cuBLAS GEMMs + Triton CE kernel)
  model.py               Llama-style model with swappable kernel sets
  reference.py           plain-PyTorch oracles (and the eager baseline)
csrc/                    CUDA C++: rmsnorm.cu, swiglu.cu, common.cuh (128-bit packs, block reductions)
tests/                   pytest: outputs + gradients vs reference, fp32/bf16, edge cases
bench/                   microbenchmarks, end-to-end training benchmark, Nsight Compute script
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
pytest -m "slow or not slow"        # 49 tests
python -m bench.bench_kernels       # -> results/kernels_h100.json
python -m bench.bench_train         # -> results/train_h100.json  (or --variant ours:0 per GPU, then --merge)
python -m bench.bench_train --parity 200
python scripts/make_tables.py
```

Requires an NVIDIA GPU, a CUDA 12.x toolkit for the C++ extension, and Python 3.10+. Results above are from one H100 80GB HBM3 (SXM).

## Tests

Every kernel is checked against `ftk/reference.py` for both outputs and gradients, in fp32 and bf16. The cases include:
- non-power-of-two hidden sizes (3000) and a single row
- non-contiguous inputs (transposed views, the two halves of a fused gate/up projection)
- RoPE on `.view()`s of projection outputs, with GQA
- fp32 accumulation of the bf16 RMSNorm weight gradient over 16K rows
- `ignore_index` rows, including a whole ignored chunk
- upstream-gradient scaling
- cross-entropy under `torch.compile`
- peak memory under half of eager's
- a 32K-token × 128K-vocabulary case (N·V > 2³¹) for 64-bit indexing
- full-model loss and gradient parity against eager

## Limitations

- **Single GPU, one model size, one sequence length.** No multi-GPU, FP8 or attention kernels (attention uses PyTorch SDPA).
- **Pure-bf16 training recipe** (bf16 parameters and AdamW states), the same for every variant. This repo doesn't test mixed precision with fp32 master weights.
- **Fused cross-entropy** computes gradients during the forward pass, which is the standard design for this op. It doesn't support a second backward through the same graph, and `torch.compile` treats it as an opaque call (a graph break).
- **No Nsight Compute numbers.** The H100 machine used denies GPU performance counters to non-admin users (`ERR_NVGPUCTRPERM`), so `bench/ncu_profile.sh` exists but has no committed results. Bandwidth numbers are CUDA-event timings against minimum traffic.
- **Batch-size sweep is coarse:** it only tries {2, 4, 8, 12, 16, 24, 32}.

## License

MIT
