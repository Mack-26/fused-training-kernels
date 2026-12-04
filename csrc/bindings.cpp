#include <torch/extension.h>

std::vector<torch::Tensor> rmsnorm_fwd(torch::Tensor x, torch::Tensor w, double eps);
std::vector<torch::Tensor> rmsnorm_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor w,
                                       torch::Tensor rstd);

torch::Tensor swiglu_fwd(torch::Tensor g, torch::Tensor u);
std::vector<torch::Tensor> swiglu_bwd(torch::Tensor dy, torch::Tensor g, torch::Tensor u);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rmsnorm_fwd", &rmsnorm_fwd, "RMSNorm forward (CUDA)");
  m.def("rmsnorm_bwd", &rmsnorm_bwd, "RMSNorm backward (CUDA)");
  m.def("swiglu_fwd", &swiglu_fwd, "SwiGLU forward (CUDA)");
  m.def("swiglu_bwd", &swiglu_bwd, "SwiGLU backward (CUDA)");
}
