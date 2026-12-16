"""Capture one warmed four-request Llama replay with per-step NVTX ranges."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

from scale_run import Nano, replay


def capture(arm):
    root = Path(os.environ["OUT"])
    weights = os.environ["LARGE"]
    ids = json.loads((root / "llama.ids").read_text())
    engine = Nano(weights, arm)
    rows = [[0, 8064, 128]] * 4
    warm = replay(engine, rows, ids)
    original = engine.step
    steps = []

    def step():
        with torch.cuda.nvtx.range(f"llama_step_{len(steps)}"):
            events = original()
        steps.append([i for i, _ in events])
        return events

    engine.step = step
    torch.cuda.synchronize()
    with torch.cuda.profiler.profile():
        run = replay(engine, rows, ids)
        torch.cuda.synchronize()
    assert warm["hash"] == run["hash"]
    result = {
        "arm": arm,
        "revision": Path(weights).name,
        "inputs": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "outputs": run["hash"],
        "steps": steps,
        "gpu": torch.cuda.get_device_name(),
    }
    (root / f"{arm}_steps.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    capture(sys.argv[1])
