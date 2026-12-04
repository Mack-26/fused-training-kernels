// RMSNorm forward/backward in CUDA C++.
//
//  * Register-cached rows: each thread owns PACKS 128-bit packs of the row (VEC elements
//    each), loaded once into registers, so a row is read from HBM exactly once per pass.
//  * Reductions: warp shuffles + one shared-memory slot per warp (no atomics).
//  * All math in fp32; the forward saves rstd so the backward never recomputes it.
//  * Backward: a persistent grid (~2 blocks/SM) where each block walks a contiguous range
//    of rows. The weight slice is loaded into registers once per block, and each thread
//    accumulates its columns of dweight in fp32 registers; one partial row per block is
//    written at the end and the [grid, H] partials are summed by the caller.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "common.cuh"

template <typename T, int VEC, int PACKS>
__global__ void rmsnorm_fwd_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                   T* __restrict__ y, float* __restrict__ rstd, int H,
                                   float eps) {
  __shared__ float scratch[32];
  const int64_t row = blockIdx.x;
  const T* xr = x + row * H;
  T* yr = y + row * H;

  Pack<T, VEC> px[PACKS];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < PACKS; ++k) {
    const int i = (threadIdx.x + k * blockDim.x) * VEC;
    if (i < H) {
      px[k] = load_pack<T, VEC>(xr + i);
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        const float f = static_cast<float>(px[k].v[j]);
        ss += f * f;
      }
    }
  }
  const float r = rsqrtf(block_sum(ss, scratch) / H + eps);
  if (threadIdx.x == 0) rstd[row] = r;

#pragma unroll
  for (int k = 0; k < PACKS; ++k) {
    const int i = (threadIdx.x + k * blockDim.x) * VEC;
    if (i < H) {
      const auto pw = load_pack<T, VEC>(w + i);
      Pack<T, VEC> out;
#pragma unroll
      for (int j = 0; j < VEC; ++j)
        out.v[j] =
            static_cast<T>(static_cast<float>(px[k].v[j]) * r * static_cast<float>(pw.v[j]));
      store_pack<T, VEC>(yr + i, out);
    }
  }
}

template <typename T, int VEC, int PACKS>
__global__ void rmsnorm_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ x,
                                   const T* __restrict__ w, const float* __restrict__ rstd,
                                   T* __restrict__ dx, float* __restrict__ dw_part, int N, int H,
                                   int rows_per_block) {
  __shared__ float scratch[32];
  float wf[PACKS][VEC], dw[PACKS][VEC];
#pragma unroll
  for (int k = 0; k < PACKS; ++k) {
    const int i = (threadIdx.x + k * blockDim.x) * VEC;
    Pack<T, VEC> pw;
    if (i < H) pw = load_pack<T, VEC>(w + i);
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      wf[k][j] = i < H ? static_cast<float>(pw.v[j]) : 0.f;
      dw[k][j] = 0.f;
    }
  }

  const int start = blockIdx.x * rows_per_block;
  const int end = min(start + rows_per_block, N);
  for (int row = start; row < end; ++row) {
    const int64_t off = static_cast<int64_t>(row) * H;
    const float r = rstd[row];
    Pack<T, VEC> px[PACKS], pd[PACKS];
    float dot = 0.f;
#pragma unroll
    for (int k = 0; k < PACKS; ++k) {
      const int i = (threadIdx.x + k * blockDim.x) * VEC;
      if (i < H) {
        px[k] = load_pack<T, VEC>(x + off + i);
        pd[k] = load_pack<T, VEC>(dy + off + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j)
          dot += static_cast<float>(px[k].v[j]) * wf[k][j] * static_cast<float>(pd[k].v[j]);
      }
    }
    const float c = block_sum(dot, scratch) * r / H;  // mean(x_hat * w * dy)
#pragma unroll
    for (int k = 0; k < PACKS; ++k) {
      const int i = (threadIdx.x + k * blockDim.x) * VEC;
      if (i < H) {
        Pack<T, VEC> out;
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
          const float xh = static_cast<float>(px[k].v[j]) * r;
          const float g = static_cast<float>(pd[k].v[j]);
          out.v[j] = static_cast<T>((wf[k][j] * g - xh * c) * r);
          dw[k][j] += g * xh;
        }
        store_pack<T, VEC>(dx + off + i, out);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < PACKS; ++k) {
    const int i = (threadIdx.x + k * blockDim.x) * VEC;
    if (i < H)
#pragma unroll
      for (int j = 0; j < VEC; ++j)
        dw_part[static_cast<int64_t>(blockIdx.x) * H + i + j] = dw[k][j];
  }
}

#define FTK_CHECK(t)                                       \
  TORCH_CHECK((t).is_cuda(), #t " must be a CUDA tensor"); \
  TORCH_CHECK((t).is_contiguous(), #t " must be contiguous")

// Launch geometry: up to 1024 threads, each holding PACKS packs of VEC elements.
struct Geometry {
  int vec, threads, packs;
};

template <typename T>
static Geometry geometry(int64_t H, std::initializer_list<const void*> ptrs) {
  const int vec = pick_vec<T>(H, ptrs);
  const int64_t npacks = H / vec;
  const int threads = threads_for(H, vec);
  const int64_t per = (npacks + threads - 1) / threads;
  const int packs = per <= 1 ? 1 : per <= 2 ? 2 : per <= 4 ? 4 : 8;
  TORCH_CHECK(per <= 8, "hidden size too large for register-cached rows (max 8 packs/thread)");
  return {vec, threads, packs};
}

// Calls body.template operator()<VEC, PACKS>() with compile-time values chosen from g.
template <typename T, typename F>
static void dispatch(const Geometry& g, F&& body) {
  constexpr int V = 16 / sizeof(T);
  auto by_packs = [&](auto vec_c) {
    constexpr int VEC = decltype(vec_c)::value;
    switch (g.packs) {
      case 1: body.template operator()<VEC, 1>(); break;
      case 2: body.template operator()<VEC, 2>(); break;
      case 4: body.template operator()<VEC, 4>(); break;
      default: body.template operator()<VEC, 8>(); break;
    }
  };
  if (g.vec == V)
    by_packs(std::integral_constant<int, V>{});
  else
    by_packs(std::integral_constant<int, 1>{});
}

std::vector<torch::Tensor> rmsnorm_fwd(torch::Tensor x, torch::Tensor w, double eps) {
  FTK_CHECK(x);
  FTK_CHECK(w);
  TORCH_CHECK(x.dim() == 2 && w.size(0) == x.size(1), "x must be [N, H], w must be [H]");
  TORCH_CHECK(w.scalar_type() == x.scalar_type(), "cuda rmsnorm needs weight dtype == x dtype");
  const int N = x.size(0), H = x.size(1);
  auto y = torch::empty_like(x);
  auto rstd = torch::empty({N}, x.options().dtype(torch::kFloat32));
  if (N == 0) return {y, rstd};
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, x.scalar_type(), "rmsnorm_fwd", [&] {
    const auto g = geometry<scalar_t>(H, {x.data_ptr(), w.data_ptr(), y.data_ptr()});
    dispatch<scalar_t>(g, [&]<int VEC, int PACKS>() {
      rmsnorm_fwd_kernel<scalar_t, VEC, PACKS><<<N, g.threads, 0, stream>>>(
          x.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(),
          rstd.data_ptr<float>(), H, static_cast<float>(eps));
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, rstd};
}

std::vector<torch::Tensor> rmsnorm_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor w,
                                       torch::Tensor rstd) {
  FTK_CHECK(dy);
  FTK_CHECK(x);
  FTK_CHECK(w);
  FTK_CHECK(rstd);
  const int N = x.size(0), H = x.size(1);
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  int grid = std::max(1, std::min(N, 2 * sms));
  const int rows_per_block = std::max(1, (N + grid - 1) / grid);
  grid = std::max(1, (N + rows_per_block - 1) / rows_per_block);
  auto dx = torch::empty_like(x);
  auto dw_part = torch::empty({grid, H}, x.options().dtype(torch::kFloat32));
  if (N == 0) return {dx, torch::zeros_like(w)};
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, x.scalar_type(), "rmsnorm_bwd", [&] {
    const auto g = geometry<scalar_t>(
        H, {dy.data_ptr(), x.data_ptr(), w.data_ptr(), dx.data_ptr()});
    dispatch<scalar_t>(g, [&]<int VEC, int PACKS>() {
      rmsnorm_bwd_kernel<scalar_t, VEC, PACKS><<<grid, g.threads, 0, stream>>>(
          dy.data_ptr<scalar_t>(), x.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(),
          rstd.data_ptr<float>(), dx.data_ptr<scalar_t>(), dw_part.data_ptr<float>(), N, H,
          rows_per_block);
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, dw_part.sum(0).to(w.scalar_type())};
}
