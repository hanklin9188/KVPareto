"""Capture a warmed fixed QC7 cohort with Nsight Systems or Compute."""

import sys
from functools import wraps

import torch

from unified_bench import load


def mark(obj, method, name):
    fn = getattr(obj, method)

    @wraps(fn)
    def timed(*args, **kwargs):
        with torch.cuda.nvtx.range(name):
            return fn(*args, **kwargs)

    setattr(obj, method, timed)


def main():
    plan = sys.argv[1]
    _, u, data = load()
    u.run(data, plan)
    mark(u, "chunk", "prefill")
    mark(u, "emit", "output")
    mark(u, "decode", "decode")
    for layer in u.layers:
        mark(layer.self_attn.attn.window, "seal", "pack")
    torch.cuda.synchronize()
    with torch.cuda.profiler.profile(), torch.cuda.nvtx.range(plan):
        r = u.run(data, plan)
        torch.cuda.synchronize()
    print(plan, r["seconds"], flush=True)


if __name__ == "__main__":
    main()
