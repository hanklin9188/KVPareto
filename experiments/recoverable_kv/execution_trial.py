"""Matched fixed-batch ablations. Each process creates one graph and replays it."""

import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from execution_bench import bench, setup
from portable_search import quality, save
from serve_quality import measure_quality


def trial(mode, b=4, w=4):
    path = (
        Path(os.environ["OUT"])
        / ("ablation" if b == 4 else "verify")
        / (mode if b == 4 else f"{mode}_{b}_{w}")
    )
    path.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    engine = setup(mode, b, w, path)
    row = bench(mode, b, w, path, engine) if b == 4 else {}
    for split, starts in [("validation", (12, 16)), ("test", (0, 4))]:
        for j, start in enumerate(starts):
            d = path / split / f"block{j}"
            d.mkdir(exist_ok=True, parents=True)
            teacher = Path(os.environ["OUT"]) / "ablation/dense" / split / d.name
            if b % 4 or w not in (2, 4):
                raise ValueError("Expected 4-request cohorts and 2 or 4 request waves")
            if mode != "dense":
                dest = d / "teacher_8192.pt"
                if dest.is_symlink():
                    dest.unlink()
                dest.symlink_to((teacher / dest.name).resolve())
                shutil.copy(teacher / "native_8192_dense.json", d)
            engine.scheduler.block_manager.hash_to_block_id.clear()
            measure_quality(
                SimpleNamespace(
                    mode=mode, out=d, data=Path(os.environ["DATA"]), length=8192
                ),
                engine,
                split,
                start * 8193,
                copies=b // 4,
                changed_prefill=mode in ("rope", "joint", "scaled_rope") or w != 4,
            )
        row[split] = quality(path / split, mode, 2)
    save(path / "run.json", dict(mode=mode, b=b, w=w, **row))


if __name__ == "__main__":
    trial(sys.argv[1], *map(int, sys.argv[2:]))
