"""Audit timings, quality and constrained offline schedule selection."""

import json
import sys
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from interleave_report import metrics

ROOT = Path(__file__).parent / "results/unified_execution"
CALIBRATION = [
    "mixed",
    "layer7",
    "split",
    "mixed4k",
    "tile",
    "serial",
    "pod",
    "layer14",
]
NAMES = CALIBRATION + ["layer10", "third", "adaptive100", "adaptive200", "balanced"]


def limits(row):
    return [
        row["max_peak"] / 14,
        row["max_kl_mean"] / 0.002,
        row["ppl_growth"] / 0.005,
        (1 - row["agreement"]) / 0.001,
        row["worst_gap"] / 100,
    ]


def optimize(rows):
    keys = list(rows)
    a = np.array([limits(rows[k]) for k in keys]).T
    obj = np.array([rows[k]["goodput"] for k in keys])
    res = milp(
        -obj,
        integrality=np.ones(len(keys)),
        bounds=Bounds(0, 1),
        constraints=[
            LinearConstraint(np.ones(len(keys)), 1, 1),
            LinearConstraint(a, -np.inf, 1),
        ],
    )
    if res.status == 2:
        return None
    if not res.success:
        raise RuntimeError(res.message)
    idx = res.x.argmax()
    assert np.all(a[:, idx] <= 1) and np.isclose(obj[idx], obj[(a <= 1).all(0)].max())
    return keys[idx]


def summarize(root, names=NAMES):
    def load(k):
        return json.loads((root / f"{k}.json").read_text())

    q = load("unified_quality")
    base = q["qc7"]["ppl"]
    rows = {}
    for name in names:
        trials = load(name)
        assert len(trials) == 4
        runs = [metrics(t) for t in trials[1:]]
        for r, t in zip(runs, trials[1:], strict=True):
            r["goodput"] = r["interactive_100"] / t["seconds"]
        scores = q[name]
        assert len(scores) == (
            3 if name.startswith("adaptive") or name == "balanced" else 1
        )
        row = {k: median(r[k] for r in runs) for k in runs[0]}
        row.update(
            worst_gap=max(r["max_gap"] for r in runs),
            max_peak=max(r["peak_gib"] for r in runs),
            agreement=min(s["agreement"] for s in scores),
            max_kl_mean=max(s["kl"] for s in scores),
            ppl_growth=max(s["ppl"] / base - 1 for s in scores),
        )
        rows[name] = row
    speeds = {
        k: [24 * 8064 / t for t in times[1:]] for k, times in load("prefill").items()
    }
    return {
        "input_tps": speeds,
        "required": 24 * 8064 / 1.5,
        "reference_ppl": base,
        "selected": optimize(rows),
        "rows": rows,
    }


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    out = summarize(root)
    (root / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print("Selected", out["selected"])
    for name, r in out["rows"].items():
        print(
            name,
            *[
                round(r[k], 5)
                for k in (
                    "tps",
                    "ttft95",
                    "max_gap",
                    "worst_gap",
                    "goodput",
                    "agreement",
                    "ppl_growth",
                    "max_kl_mean",
                )
            ],
        )
