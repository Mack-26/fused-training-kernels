"""End-to-end training throughput and peak memory of the Llama model under each kernel set.

Each (variant, batch) measurement runs in its own subprocess so peak-memory numbers and
torch.compile caches never leak between variants.

  python -m bench.bench_train                       # full sweep -> results/train_h100.json
  python -m bench.bench_train --one ours 8 0        # single measurement (used internally)
  python -m bench.bench_train --parity 200          # loss curves: ours, ours_cuda vs eager
"""
import argparse
import json
import subprocess
import sys
import time

import torch

from bench.common import RESULTS, write
from ftk import env
from ftk.model import Llama, LlamaConfig

SEQ = 2048
VARIANTS = [("eager", False), ("eager", True), ("ours", False), ("ours", True),
            ("ours_cuda", False), ("liger", False)]


def build(kernels: str, compile_: bool, seed: int = 0):
    torch.manual_seed(seed)
    cfg = LlamaConfig()
    model = Llama(cfg, kernels).cuda().to(torch.bfloat16)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    fwd = torch.compile(model) if compile_ else model
    return cfg, model, fwd, opt


def one(kernels: str, batch: int, compile_: bool, warmup=5, steps=20) -> dict:
    cfg, model, fwd, opt = build(kernels, compile_)
    n_params = sum(p.numel() for p in model.parameters())
    g = torch.Generator(device="cuda").manual_seed(0)
    ids = torch.randint(0, cfg.vocab, (batch, SEQ + 1), device="cuda", generator=g)
    x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()

    def step():
        loss = fwd(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(steps):
        loss = step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / steps
    return dict(kernels=kernels, compile=compile_, batch=batch, seq=SEQ, params=n_params,
                step_ms=dt * 1e3, tokens_per_s=batch * SEQ / dt,
                peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30, loss=loss.item())


def _sub(kernels, batch, compile_):
    cmd = [sys.executable, "-m", "bench.bench_train", "--one", kernels, str(batch),
           str(int(compile_))]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        oom = "OutOfMemory" in p.stderr or "out of memory" in p.stderr
        return {"oom": True} if oom else {"error": p.stderr[-2000:]}
    return json.loads(p.stdout.strip().splitlines()[-1])


def repeated(kernels, batch, compile_, n):
    """Run a configuration n times (fresh process each) -> median row + spread."""
    runs = [_sub(kernels, batch, compile_) for _ in range(n)]
    ok = [r for r in runs if "tokens_per_s" in r]
    if len(ok) < n:
        return next(r for r in runs if "tokens_per_s" not in r)
    tps = sorted(r["tokens_per_s"] for r in ok)
    med = sorted(ok, key=lambda r: r["tokens_per_s"])[n // 2]
    return dict(med, repeats=n, tokens_per_s_min=tps[0], tokens_per_s_max=tps[-1],
                tokens_per_s_all=tps)


def parity(steps: int) -> dict:
    curves = {}
    for kernels in ("eager", "ours", "ours_cuda"):
        cfg, model, fwd, opt = build(kernels, False, seed=0)
        g = torch.Generator(device="cuda").manual_seed(123)
        losses = []
        for _ in range(steps):
            ids = torch.randint(0, 512, (4, SEQ + 1), device="cuda", generator=g)  # learnable
            loss = fwd(ids[:, :-1].contiguous(), ids[:, 1:].contiguous())
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        curves[kernels] = losses
        del model, opt, fwd
        torch.cuda.empty_cache()
    diffs = {k: max(abs(a - b) for a, b in zip(curves["eager"], curves[k]))
             for k in ("ours", "ours_cuda")}
    return dict(steps=steps, curves=curves, max_abs_diff=diffs,
                final={k: v[-1] for k, v in curves.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=3)
    ap.add_argument("--parity", type=int)
    ap.add_argument("--batches", default="2,4,8,12,16,24,32")
    ap.add_argument("--fixed-batch", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--variant", help="run one variant, e.g. ours:0 (kernels:compile)")
    ap.add_argument("--merge", action="store_true", help="merge results/train_part_*.json")
    args = ap.parse_args()

    if args.merge:
        parts = sorted(RESULTS.glob("train_part_*.json"))
        rows = []
        for p in parts:
            d = json.loads(p.read_text())
            for r in d["rows"]:
                r["git_commit"] = d["env"]["git_commit"]  # parts may come from different commits
                rows.append(r)
        envs = [json.loads(p.read_text())["env"] for p in parts]
        write("train_h100.json", {"env": envs[0], "rows": rows})
        for p in parts:
            p.unlink()
        print(f"merged {len(parts)} parts, {len(rows)} rows")
        return

    if args.one:
        k, b, c = args.one
        print(json.dumps(one(k, int(b), bool(int(c)))))
        return
    if args.parity:
        res = parity(args.parity)
        write("parity_h100.json", {"env": env.capture(), **res})
        print("max per-step |loss - loss_eager| over", res["steps"], "steps:", res["max_abs_diff"])
        return

    variants = VARIANTS
    if args.variant:
        k, c = args.variant.split(":")
        variants = [(k, bool(int(c)))]
    rows = []
    for kernels, comp in variants:
        # same batch for every variant: apples-to-apples throughput and memory
        r = repeated(kernels, args.fixed_batch, comp, args.repeats)
        r.update(kernels=kernels, compile=comp, mode="fixed_batch")
        rows.append(r)
        print(r, flush=True)
        # largest batch that fits, and its throughput
        best = None
        for b in map(int, args.batches.split(",")):
            r = _sub(kernels, b, comp)
            if "tokens_per_s" not in r:
                break
            best = r
        if best:
            best = repeated(kernels, best["batch"], comp, args.repeats)
            best.update(mode="max_batch")
            rows.append(best)
            print(best, flush=True)
    name = (f"train_part_{variants[0][0]}_{int(variants[0][1])}.json" if args.variant
            else "train_h100.json")
    write(name, {"env": env.capture(), "rows": rows})


if __name__ == "__main__":
    main()
