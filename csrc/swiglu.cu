// SwiGLU y = silu(gate) * up, forward and backward in CUDA C++.
// Grid-stride loop over 128-bit packs (8 x bf16 or 4 x fp32 per load); fp32 math;
// backward recomputes sigmoid(gate) rather than storing it.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "common.cuh"

__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + __expf(-x)); }

template <typename T, int VEC>
__global__ void swiglu_fwd_kernel(const T* __restrict__ g, const T* __restrict__ u,
                                  T* __restrict__ y, int64_t n) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x * VEC;
  for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * VEC; i < n;
       i += stride) {
    auto pg = load_pack<T, VEC>(g + i);
    auto pu = load_pack<T, VEC>(u + i);
    Pack<T, VEC> out;
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const float a = static_cast<float>(pg.v[j]);
      out.v[j] = static_cast<T>(a * sigmoidf_(a) * static_cast<float>(pu.v[j]));
    }
    store_pack<T, VEC>(y + i, out);
  }
}

template <typename T, int VEC>
__global__ void swiglu_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ g,
                                  const T* __restrict__ u, T* __restrict__ dg,
                                  T* __restrict__ du, int64_t n) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x * VEC;
  for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * VEC; i < n;
       i += stride) {
    auto pd = load_pack<T, VEC>(dy + i);
    auto pg = load_pack<T, VEC>(g + i);
    auto pu = load_pack<T, VEC>(u + i);
    Pack<T, VEC> og, ou;
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const float d = static_cast<float>(pd.v[j]);
      const float a = static_cast<float>(pg.v[j]);
      const float b = static_cast<float>(pu.v[j]);
      const float s = sigmoidf_(a);
      og.v[j] = static_cast<T>(d * b * s * (1.f + a * (1.f - s)));
      ou.v[j] = static_cast<T>(d * a * s);
    }
    store_pack<T, VEC>(dg + i, og);
    store_pack<T, VEC>(du + i, ou);
  }
}

static int grid_for(int64_t n, int vec, int threads) {
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t needed = (n / vec + threads - 1) / threads;
  return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(needed, sms * 16)));
}

#define FTK_VEC_SWITCH(T, vec, ...)        \
  [&] {                                    \
    if ((vec) == 16 / sizeof(T)) {         \
      constexpr int VEC = 16 / sizeof(T);  \
      __VA_ARGS__();                       \
    } else {                               \
      constexpr int VEC = 1;               \
      __VA_ARGS__();                       \
    }                                      \
  }()

torch::Tensor swiglu_fwd(torch::Tensor g, torch::Tensor u) {
  TORCH_CHECK(g.is_cuda() && u.device() == g.device(), "gate/up must be on the same CUDA device");
  TORCH_CHECK(g.is_contiguous() && u.is_contiguous(), "gate/up must be contiguous");
  TORCH_CHECK(g.sizes() == u.sizes() && g.scalar_type() == u.scalar_type(),
              "gate/up must have the same shape and dtype");
  auto y = torch::empty_like(g);
  const int64_t n = g.numel();
  if (n == 0) return y;
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, g.scalar_type(), "swiglu_fwd", [&] {
    const int vec = pick_vec<scalar_t>(n, {g.data_ptr(), u.data_ptr(), y.data_ptr()});
    FTK_VEC_SWITCH(scalar_t, vec, [&] {
      swiglu_fwd_kernel<scalar_t, VEC><<<grid_for(n, VEC, 256), 256, 0, stream>>>(
          g.data_ptr<scalar_t>(), u.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n);
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

std::vector<torch::Tensor> swiglu_bwd(torch::Tensor dy, torch::Tensor g, torch::Tensor u) {
  TORCH_CHECK(g.is_cuda() && u.device() == g.device() && dy.device() == g.device(),
              "dy/gate/up must be on the same CUDA device");
  TORCH_CHECK(dy.is_contiguous() && g.is_contiguous() && u.is_contiguous(),
              "dy/gate/up must be contiguous");
  TORCH_CHECK(dy.sizes() == g.sizes() && g.sizes() == u.sizes() &&
                  dy.scalar_type() == g.scalar_type() && u.scalar_type() == g.scalar_type(),
              "dy/gate/up must have the same shape and dtype");
  auto dg = torch::empty_like(g);
  auto du = torch::empty_like(u);
  const int64_t n = g.numel();
  if (n == 0) return {dg, du};
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, g.scalar_type(), "swiglu_bwd", [&] {
    const int vec = pick_vec<scalar_t>(
        n, {dy.data_ptr(), g.data_ptr(), u.data_ptr(), dg.data_ptr(), du.data_ptr()});
    FTK_VEC_SWITCH(scalar_t, vec, [&] {
      swiglu_bwd_kernel<scalar_t, VEC><<<grid_for(n, VEC, 256), 256, 0, stream>>>(
          dy.data_ptr<scalar_t>(), g.data_ptr<scalar_t>(), u.data_ptr<scalar_t>(),
          dg.data_ptr<scalar_t>(), du.data_ptr<scalar_t>(), n);
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dg, du};
}
