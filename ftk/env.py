"""Record the hardware/software environment alongside every benchmark result."""
import datetime
import subprocess

import torch
import triton


def _cmd(args):
    try:
        return subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def capture() -> dict:
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "none"
    driver = _cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).splitlines()
    return {
        "gpu": gpu,
        "driver": driver[0] if driver else "unknown",
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "git_commit": _cmd(["git", "rev-parse", "--short", "HEAD"]),
        # source changes only: results/ is rewritten by the benchmarks themselves
        "git_dirty": _cmd(["git", "status", "--porcelain", "--untracked-files=no", "--", ".",
                           ":!results"]) != "",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }
