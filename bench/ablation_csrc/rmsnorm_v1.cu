// ABLATION ONLY: the first CUDA RMSNorm (commit 0d72864), kept to reproduce the
// "two-pass + shared-memory dW" vs "register-cached rows" comparison in the README.
// Not used by ftk.
// RMSNorm forward/backward in CUDA C++.
//  * one thread block per row (forward), 128-bit vectorized global loads/stores
//  * reductions: warp shuffles + one shared-memory slot per warp (no atomics)
//  * all math in fp32; rstd saved for the backward pass
//  * backward: each block walks a contiguous range of rows; the weight gradient is kept in
//    fp32 shared memory, owned column-wise by threads (no atomics, no races), then written
//    once per block as a partial row and reduced on the host side.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "common.cuh"

template <typename T, int VEC>
__global__ void rmsnorm_fwd_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                   T* __restrict__ y, float* __restrict__ rstd, int H,
                                   float eps) {
  __shared__ float scratch[32];
  const int64_t row = blockIdx.x;
  const T* xr = x + row * H;
  T* yr = y + row * H;

  float ss = 0.f;
  for (int i = threadIdx.x * VEC; i < H; i += blockDim.x * VEC) {
    auto p = load_pack<T, VEC>(xr + i);
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      float f = static_cast<float>(p.v[j]);
      ss += f * f;
    }
  }
  const float r = rsqrtf(block_sum(ss, scratch) / H + eps);
  if (threadIdx.x == 0) rstd[row] = r;

  for (int i = threadIdx.x * VEC; i < H; i += blockDim.x * VEC) {
    auto px = load_pack<T, VEC>(xr + i);  // second read of the row hits L1/L2
    auto pw = load_pack<T, VEC>(w + i);
    Pack<T, VEC> out;
#pragma unroll
    for (int j = 0; j < VEC; ++j)
      out.v[j] = static_cast<T>(static_cast<float>(px.v[j]) * r * static_cast<float>(pw.v[j]));
    store_pack<T, VEC>(yr + i, out);
  }
}

template <typename T, int VEC>
__global__ void rmsnorm_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ x,
                                   const T* __restrict__ w, const float* __restrict__ rstd,
                                   T* __restrict__ dx, float* __restrict__ dw_part, int N, int H,
                                   int rows_per_block) {
  extern __shared__ float dw_acc[];  // [H] fp32, column i owned by one thread
  __shared__ float scratch[32];
  for (int i = threadIdx.x * VEC; i < H; i += blockDim.x * VEC)
#pragma unroll
    for (int j = 0; j < VEC; ++j) dw_acc[i + j] = 0.f;

  const int start = blockIdx.x * rows_per_block;
  const int end = min(start + rows_per_block, N);
  for (int row = start; row < end; ++row) {
    const int64_t off = static_cast<int64_t>(row) * H;
    const float r = rstd[row];
    float dot = 0.f;
    for (int i = threadIdx.x * VEC; i < H; i += blockDim.x * VEC) {
      auto px = load_pack<T, VEC>(x + off + i);
      auto pd = load_pack<T, VEC>(dy + off + i);
      auto pw = load_pack<T, VEC>(w + i);
#pragma unroll
      for (int j = 0; j < VEC; ++j)
        dot += static_cast<float>(px.v[j]) * r * static_cast<float>(pw.v[j]) *
               static_cast<float>(pd.v[j]);
    }
    const float c = block_sum(dot, scratch) / H;
    for (int i = threadIdx.x * VEC; i < H; i += blockDim.x * VEC) {
      auto px = load_pack<T, VEC>(x + off + i);
      auto pd = load_pack<T, VEC>(dy + off + i);
      auto pw = load_pack<T, VEC>(w + i);
      Pack<T, VEC> out;
#pragma unroll
      for (int j = 0; j < VEC; ++j) {
        const float xh = static_cast<float>(px.v[j]) * r;
        const float g = static_cast<float>(pd.v[j]);
        out.v[j] = static_cast<T>((static_cast<float>(pw.v[j]) * g - xh * c) * r);
        dw_acc[i + j] += g * xh;
      }
      store_pack<T, VEC>(dx + off + i, out);
    }
  }
  for (int i = threadIdx.x * VEC; i < H; i += blockDim.x * VEC)
#pragma unroll
    for (int j = 0; j < VEC; ++j)
      dw_part[static_cast<int64_t>(blockIdx.x) * H + i + j] = dw_acc[i + j];
}

#define FTK_CHECK(t)                                                     \
  TORCH_CHECK((t).is_cuda(), #t " must be a CUDA tensor");               \
  TORCH_CHECK((t).is_contiguous(), #t " must be contiguous")

#define FTK_DISPATCH_VEC(T, vec, ...)                     \
  [&] {                                                   \
    constexpr int V = 16 / sizeof(T);                     \
    if ((vec) == V) {                                     \
      constexpr int VEC = V;                              \
      __VA_ARGS__();                                      \
    } else {                                              \
      constexpr int VEC = 1;                              \
      __VA_ARGS__();                                      \
    }                                                     \
  }()

std::vector<torch::Tensor> rmsnorm_fwd(torch::Tensor x, torch::Tensor w, double eps) {
  FTK_CHECK(x);
  FTK_CHECK(w);
  TORCH_CHECK(x.dim() == 2 && w.size(0) == x.size(1), "x must be [N, H], w must be [H]");
  const int N = x.size(0), H = x.size(1);
  auto y = torch::empty_like(x);
  auto rstd = torch::empty({N}, x.options().dtype(torch::kFloat32));
  if (N == 0) return {y, rstd};
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, x.scalar_type(), "rmsnorm_fwd", [&] {
    const int vec = pick_vec<scalar_t>(H, {x.data_ptr(), w.data_ptr(), y.data_ptr()});
    FTK_DISPATCH_VEC(scalar_t, vec, [&] {
      rmsnorm_fwd_kernel<scalar_t, VEC><<<N, threads_for(H, VEC), 0, stream>>>(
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
  const int rows_per_block = (N + grid - 1) / grid;
  grid = std::max(1, (N + rows_per_block - 1) / rows_per_block);
  auto dx = torch::empty_like(x);
  auto dw_part = torch::zeros({grid, H}, x.options().dtype(torch::kFloat32));
  if (N == 0) return {dx, dw_part.sum(0).to(w.scalar_type())};
  const size_t smem = static_cast<size_t>(H) * sizeof(float);
  TORCH_CHECK(smem <= 200 * 1024, "hidden size too large for shared-memory dw accumulator");
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, x.scalar_type(), "rmsnorm_bwd", [&] {
    const int vec =
        pick_vec<scalar_t>(H, {dy.data_ptr(), x.data_ptr(), w.data_ptr(), dx.data_ptr()});
    FTK_DISPATCH_VEC(scalar_t, vec, [&] {
      auto kernel = rmsnorm_bwd_kernel<scalar_t, VEC>;
      if (smem > 48 * 1024)
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      kernel<<<grid, threads_for(H, VEC), smem, stream>>>(
          dy.data_ptr<scalar_t>(), x.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(),
          rstd.data_ptr<float>(), dx.data_ptr<scalar_t>(), dw_part.data_ptr<float>(), N, H,
          rows_per_block);
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, dw_part.sum(0).to(w.scalar_type())};
}
