"""Render the README result tables from results/*.json (so README numbers always come from
recorded runs)."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def kernels_table():
    d = json.loads((R / "kernels_h100.json").read_text())
    rows = d["rows"]
    out = []
    for op in ("rmsnorm", "swiglu", "rope"):
        sub = [r for r in rows if r["op"] == op]
        if not sub:
            continue
        out.append(f"\n**{op}** (bf16)\n")
        out.append("| shape | pass | impl | wall (ms) | GPU time (ms) | GB/s | % of HBM peak | GPU-time speedup vs eager |")
        out.append("|---|---|---|---:|---:|---:|---:|---:|")
        for shape in sorted({tuple(r["shape"]) for r in sub}):
            for p in ("fwd", "fwd+bwd"):
                grp = [r for r in sub if tuple(r["shape"]) == shape and r["pass"] == p]
                if not grp:
                    continue
                t = lambda r: r.get("graph_ms") or r["ms"]
                eager = next(t(r) for r in grp if r["impl"] == "eager")
                best = max(r["pct_peak"] for r in grp)
                for r in grp:
                    pct = f"{r['pct_peak']:.1f}%"
                    pct = f"**{pct}**" if r["pct_peak"] == best else pct
                    gms = f"{r['graph_ms']:.3f}" if r.get("graph_ms") else "–"
                    out.append(f"| {list(shape)} | {p} | {r['impl']} | {r['ms']:.3f} | {gms} | "
                               f"{r['gbps']:.0f} | {pct} | {eager / t(r):.2f}x |")
    sub = [r for r in rows if r["op"] == "linear_cross_entropy"]
    if sub:
        out.append("\n**fused linear + cross-entropy** (bf16, fwd+bwd, H=4096, V=128256)\n")
        out.append("| tokens | impl | time (ms, median of 5 interleaved) | range | peak extra memory (MB) | memory vs eager |")
        out.append("|---:|---|---:|---:|---:|---:|")
        for N in sorted({r["shape"][0] for r in sub}):
            grp = [r for r in sub if r["shape"][0] == N]
            em = next(r["peak_mem_mb"] for r in grp if r["impl"] == "eager")
            for r in grp:
                rng = f"{r['ms_min']:.1f}–{r['ms_max']:.1f}" if "ms_min" in r else "–"
                out.append(f"| {N} | {r['impl']} | {r['ms']:.2f} | {rng} | {r['peak_mem_mb']:.0f} | "
                           f"{r['peak_mem_mb'] / em:.2f}x |")
    return "\n".join(out), d["env"]


def train_table():
    d = json.loads((R / "train_h100.json").read_text())
    out = ["| kernels | torch.compile | batch x seq | tokens/s (median of 3) | range | step (ms) | peak mem (GB) |",
           "|---|---|---|---:|---:|---:|---:|"]
    for mode, title in (("fixed_batch", "same batch"), ("max_batch", "largest batch that fits")):
        out.append(f"| **{title}** | | | | | | |")
        for r in d["rows"]:
            if r.get("mode") != mode:
                continue
            if "tokens_per_s" not in r:
                out.append(f"| {r['kernels']} | {r['compile']} | – | "
                           f"{'OOM' if r.get('oom') else 'error'} | | | |")
                continue
            rng = (f"{r['tokens_per_s_min']:,.0f}–{r['tokens_per_s_max']:,.0f}"
                   if "tokens_per_s_min" in r else "–")
            out.append(f"| {r['kernels']} | {r['compile']} | {r['batch']} x {r['seq']} | "
                       f"{r['tokens_per_s']:,.0f} | {rng} | {r['step_ms']:.0f} | "
                       f"{r['peak_mem_gb']:.1f} |")
    return "\n".join(out), d["env"]


def ablations_table():
    d = json.loads((R / "ablations_h100.json").read_text())
    out = ["| ablation | variant | shape | time (ms) | % of HBM peak | peak extra mem (MB) |",
           "|---|---|---|---:|---:|---:|"]
    for r in d["rows"]:
        pct = f"{r['pct_peak']:.1f}%" if "pct_peak" in r else "–"
        mem = f"{r['peak_mem_mb']:.0f}" if "peak_mem_mb" in r else "–"
        label = r["variant"] + (f" ({r['chunk_rows']} rows/chunk)" if "chunk_rows" in r else "")
        out.append(f"| {r['ablation']} | {label} | {r['shape']} | {r['ms']:.3f} | {pct} | {mem} |")
    return "\n".join(out), d["env"]


if __name__ == "__main__":
    for f in (kernels_table, train_table, ablations_table):
        try:
            t, e = f()
            print(t)
            print("\nenv:", e)
        except FileNotFoundError as ex:
            print("missing", ex.filename)
