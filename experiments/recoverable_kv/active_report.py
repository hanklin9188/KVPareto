"""Offline graph and prefill schedule selection over measured joint configurations."""

import json
import sys
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from interleave_report import metrics

ROOT = Path(__file__).parent / "results/active_graph"
NAMES = tuple(
    f"{m}_{p}"
    for p in ("tile", "split")
    for m in ("fixed", "exit", "compact", "active")
)
LIMITS = {
    "peak_gib": 14.0,
    "worst_gap": 100.0,
    "kl": 0.002,
    "growth": 0.005,
    "disagreement": 0.001,
}


def choose(rows, limits=LIMITS):
    """One binary per measured (graph policy, chunk length, layer depth)."""
    keys = list(rows)
    if not keys:
        return None
    a = np.array([[rows[k][metric] for k in keys] for metric in limits])
    upper = np.array(list(limits.values()))
    value = np.array([rows[k]["goodput"] for k in keys])
    if not np.isfinite(a).all() or not np.isfinite(value).all():
        raise ValueError("Invalid measurements")
    count = len(keys)
    result = milp(
        -value,
        integrality=np.ones(count),
        bounds=Bounds(0, 1),
        constraints=[
            LinearConstraint(np.ones(count), 1, 1),
            LinearConstraint(a, -np.inf, upper),
        ],
    )
    valid = (a <= upper[:, None]).all(axis=0)
    if result.status == 2 and not valid.any():
        return None
    if not result.success:
        raise RuntimeError(result.message)
    index = result.x.argmax()
    if not valid[index] or value[index] != max(value[valid]):
        raise ValueError("MILP disagrees with exhaustive search")
    return keys[index]


def report(root):
    def read(k):
        return json.loads((root / f"{k}.json").read_text())

    quality = read("active_quality")
    rows = {}
    for name in NAMES:
        samples = read(name)
        if len(samples) != 4:
            raise ValueError(f"{name} needs warmup plus three trials")
        runs = []
        for sample in samples[1:]:
            r = metrics(sample)
            r["goodput"] = r["interactive_100"] / sample["seconds"]
            runs.append(r)
        q = quality[name]
        row = {k: median(r[k] for r in runs) for k in runs[0]}
        row.update(
            worst_gap=max(r["max_gap"] for r in runs),
            peak_gib=max(r["peak_gib"] for r in runs),
            kl=q["kl"],
            growth=q["ppl"] / quality["qc7"]["ppl"] - 1,
            disagreement=1 - q["agreement"],
            min_tps=min(r["tps"] for r in runs),
            max_tps=max(r["tps"] for r in runs),
            met=[r["interactive_100"] for r in runs],
        )
        baseline = read("fixed_" + name.split("_")[1])
        row["paired_tps_delta_pct"] = [
            100 * (ref["seconds"] / trial["seconds"] - 1)
            for ref, trial in zip(baseline[1:], samples[1:], strict=True)
        ]
        rows[name] = row
    return {
        "selected": choose(rows),
        "limits": LIMITS,
        "rows": rows,
        "one_ms": {k: median(v[1:]) for k, v in read("one").items()},
    }


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    summary = report(root)
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(summary["selected"])
    for name, r in summary["rows"].items():
        print(
            name,
            *[
                round(r[k], 5)
                for k in (
                    "tps",
                    "ttft95",
                    "worst_gap",
                    "goodput",
                    "disagreement",
                    "kl",
                    "peak_gib",
                )
            ],
            r["met"],
        )
