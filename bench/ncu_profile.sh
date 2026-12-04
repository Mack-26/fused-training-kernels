#!/usr/bin/env bash
# Nsight Compute: duration, DRAM bytes and DRAM throughput (% of peak) for every ftk kernel.
# Usage (on lgn9):  source scripts/env.sh && CUDA_VISIBLE_DEVICES=0 bash bench/ncu_profile.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NCU=${NCU:-$CUDA_HOME/bin/ncu}
"$NCU" --csv --page raw \
  -k 'regex:rmsnorm|swiglu|rope' \
  --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed \
  python -m bench.ncu_target > results/ncu_raw.csv
python - <<'PY'
import csv
rows = list(csv.DictReader(open("results/ncu_raw.csv")))
rows = [r for r in rows if r.get("Kernel Name") and r["Kernel Name"] != "Kernel Name" and r.get("gpu__time_duration.sum", "").replace(".", "").isdigit()]
with open("results/ncu_summary.md", "w") as f:
    f.write("| kernel | time (us) | DRAM read (MB) | DRAM write (MB) | DRAM throughput (% of peak) |\n|---|---:|---:|---:|---:|\n")
    for r in rows:
        name = r["Kernel Name"].split("(")[0].split("<")[0]
        t = float(r["gpu__time_duration.sum"]) / 1e3
        rd = float(r["dram__bytes_read.sum"]) / 1e6
        wr = float(r["dram__bytes_write.sum"]) / 1e6
        f.write(f"| {name} | {t:.1f} | {rd:.0f} | {wr:.0f} | {float(r['dram__throughput.avg.pct_of_peak_sustained_elapsed']):.1f}% |\n")
print(open("results/ncu_summary.md").read())
PY
