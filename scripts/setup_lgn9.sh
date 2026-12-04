#!/usr/bin/env bash
# One-time environment setup on lgn9 (8x H100). Keeps everything off /scratch4 (nearly full).
set -euo pipefail
ROOT=/z/home/aromanan
VENV=$ROOT/ftk_env
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install triton==3.5.1 pytest ninja liger-kernel
pip install -e "$(dirname "$0")/.." --no-deps
