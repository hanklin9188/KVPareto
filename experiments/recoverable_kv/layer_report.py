"""Audit native trials and locked decisions without weights or CUDA."""

import sys
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import spearmanr

from layer_solver import OPTIONS, select_measured
from portable_search import LIMITS, bounds, quality, read, save

ROOT = Path(__file__).parent / "results/layer"
MODELS = {
    "qwen": (28, 8, 128),
    "large": (28, 8, 128),
    "llama": (16, 8, 64),
    "smol": (32, 5, 64),
}


def audit(root, name):
    layers, h, d = MODELS[name]
    locked = read(root / "locked.json")
    grid = locked["validation"]
    test = read(root / "result.json")
    train, hold = [
        np.array(read(root / file)) for file in ("sensitivity.json", "holdout.json")
    ]
    assert train.shape == hold.shape == (layers, 4, 4)
    assert locked["dense_bytes"] == 4 * 4096 * 4 * h * d * layers
    winner = max(
        (k for k, v in grid.items() if v["pass"]),
        key=lambda k: grid[k]["tps"],
        default=None,
    )
    assert locked["winner"] == winner == select_measured(grid, locked["dense_bytes"])
    assert set(test) == ({"base", "mix12", winner} - {None})
    report = {
        "winner": winner,
        "rank_corr": [
            float(spearmanr(x, y).statistic)
            for x, y in zip(train.mean(2).T, hold.mean(2).T, strict=True)
        ],
        "plans": {},
    }
    for key in grid:
        spec = read(root / key / "allocation.json")
        assert spec["plan"] == [7] * layers and spec["delay_pages"] == [0] * layers
        ids = [
            OPTIONS.index(pair)
            for pair in zip(spec["key_bits"], spec["value_bits"], strict=True)
        ]
        assert len(ids) == layers
        if key == "base":
            assert ids == [0] * layers
        else:
            assert sum(sum(OPTIONS[i]) for i in ids) <= int(key[3:]) * layers
        size = (
            4
            * h
            * sum(
                2 * 256 * d * 4
                + 14 * (256 * d * sum(OPTIONS[i]) // 8 + 4 * (256 + d))
                + 16 * 12
                for i in ids
            )
        )
        report["plans"][key] = {
            "counts": [ids.count(i) for i in range(4)],
            "saved_pct": 100 * (1 - size / locked["dense_bytes"]),
        }
        for split, rows in [("validation", grid), ("test", test)]:
            if key not in rows:
                continue
            row = rows[key]
            assert row["bytes"] == size
            assert row["pass"] == bool(
                np.all(bounds(row, "stress") <= LIMITS)
                and size <= 0.6 * locked["dense_bytes"]
            )
            assert all(
                row[k] == v for k, v in quality(root / split, key, 2, 4096).items()
            )
            assert len(row["seconds"]) == 4 and row["tps"] == 512 / median(
                row["seconds"][1:]
            )
    assert grid["mix12"]["bytes"] == grid["base"]["bytes"]
    dense = read(root / "test_dense.json")
    assert dense["tps"] == 512 / median(dense["seconds"][1:])
    report["dense_tps"] = dense["tps"]
    report["dense_ppl"] = quality(root / "test", "dense", 2, 4096)["ppl"]
    report["test"] = {
        k: {
            **{
                field: v[field]
                for field in ("tps", "ppl", "worst_pct", "stress_kl", "kl", "pass")
            },
            "gain_pct": 100 * (v["tps"] / dense["tps"] - 1),
        }
        for k, v in test.items()
    }
    return report


def main(root):
    summary = {k: audit(root / k, k) for k in MODELS}
    save(root / "summary.json", summary)
    for k, v in summary.items():
        print(k, v["winner"], v["test"])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
