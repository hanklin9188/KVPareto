"""Audit timings, quality and constrained offline schedule selection."""

import json
import sys
from pathlib import Path
from statistics import median

from interleave_report import metrics

ROOT = Path(__file__).parent / "results/unified_execution"
NAMES = ("tile", "split")


def optimize(rows):
    eligible = [
        name
        for name, r in rows.items()
        if r["max_peak"] <= 14
        and r["max_kl_mean"] <= 0.002
        and r["ppl_growth"] <= 0.005
        and r["agreement"] >= 0.999
        and r["worst_gap"] <= 100
    ]
    return max(eligible, key=lambda k: rows[k]["goodput"], default=None)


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
        (score,) = q[name]
        row = {k: median(r[k] for r in runs) for k in runs[0]}
        row.update(
            worst_gap=max(r["max_gap"] for r in runs),
            max_peak=max(r["peak_gib"] for r in runs),
            agreement=score["agreement"],
            max_kl_mean=score["kl"],
            ppl_growth=score["ppl"] / base - 1,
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
