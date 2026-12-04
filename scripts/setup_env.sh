#!/usr/bin/env bash
# One-time environment setup. Set FTK_ROOT to put the venv and caches somewhere other than $HOME
# (e.g. a large scratch filesystem).
set -euo pipefail
ROOT=${FTK_ROOT:-$HOME}
VENV=${FTK_VENV:-$ROOT/ftk_env}
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install triton==3.5.1 pytest ninja numpy liger-kernel
pip install -e "$(dirname "$0")/.." --no-deps
