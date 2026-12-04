# Source before running anything on lgn9:  source scripts/env.sh
source /z/home/aromanan/ftk_env/bin/activate
export CUDA_HOME=/usr/local/cuda-12.4          # matches torch's CUDA 12.x ABI (cuda-13 default would not)
export PATH=$CUDA_HOME/bin:$PATH
export TORCH_EXTENSIONS_DIR=/z/home/aromanan/.cache/ftk_torch_ext
export TRITON_CACHE_DIR=/z/home/aromanan/.cache/ftk_triton
export TORCH_CUDA_ARCH_LIST=9.0
