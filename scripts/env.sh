# Source before running anything:  source scripts/env.sh
# Override FTK_ROOT / FTK_VENV / CUDA_HOME as needed.
FTK_ROOT=${FTK_ROOT:-$HOME}
source "${FTK_VENV:-$FTK_ROOT/ftk_env}/bin/activate"
# nvcc must match torch's CUDA major version (cu128 wheels -> a CUDA 12.x toolkit)
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4}
export PATH=$CUDA_HOME/bin:$PATH
export TORCH_EXTENSIONS_DIR=$FTK_ROOT/.cache/ftk_torch_ext
export TRITON_CACHE_DIR=$FTK_ROOT/.cache/ftk_triton
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0}
# Some driver installs ship only libcuda.so.1 (no unversioned libcuda.so), which Triton's
# launcher links with -lcuda. If so, point Triton at a private directory holding the symlink.
if ! ldconfig -p 2>/dev/null | grep -q "libcuda.so "; then
  _libcuda=$(ldconfig -p 2>/dev/null | awk '/libcuda.so.1 /{print $NF; exit}')
  _libcuda=${_libcuda:-/lib/x86_64-linux-gnu/libcuda.so.1}
  mkdir -p "$FTK_ROOT/.cache/ftk_libcuda"
  ln -sf "$_libcuda" "$FTK_ROOT/.cache/ftk_libcuda/libcuda.so"
  export TRITON_LIBCUDA_PATH=$FTK_ROOT/.cache/ftk_libcuda
fi
