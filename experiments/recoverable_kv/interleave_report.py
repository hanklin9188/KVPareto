"""Audit token-level timelines. Middle of three warmed runs for each metric."""

import json
import sys
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).parent / "results/interleave"
NAMES = ("serial", "two_waves", "wave", "single", "half", "quarter", "eighth")


def metrics(r, batch=24):
    times = np.asarray(r["times_ms"])
    if (
        times.shape != (batch, 128)
        or not np.isfinite(times).all()
        or not (times > 0).all()
        or times.max() > 1000 * r["seconds"]
    ):
        raise ValueError("Incomplete timeline")
    gaps = np.diff(times, axis=1)
    if gaps.min() <= 0:
        raise ValueError("Out of order")
    stats = {
        "tps": batch * 128 / r["seconds"],
        "ttft95": np.percentile(times[:, 0], 95),
        "first_ttft": times[:, 0].min(),
        "second95": np.percentile(gaps[:, 0], 95),
        "gap95": np.percentile(gaps, 95),
        "gap99": np.percentile(gaps, 99),
        "max_gap": gaps.max(),
        "peak_gib": r["peak"] / 2**30,
        "slow_count": int((gaps > 100).sum()),
        "completion95": np.percentile(times[:, -1], 95),
    }
    for limit in [100, 200, 400, 800]:
        stats[f"within_{limit}"] = int((gaps.max(1) <= limit).sum())
        stats[f"interactive_{limit}"] = int(
            ((gaps.max(1) <= limit) & (times[:, 0] <= 1500)).sum()
        )
    return stats


def summarize(root):
    out = {}
    for name in NAMES:
        samples = json.loads((root / f"{name}.json").read_text())
        assert len(samples) == 4
        runs = [metrics(r) for r in samples[1:]]
        row = {k: median(r[k] for r in runs) for k in runs[0]}
        row["worst_gap"] = max(r["max_gap"] for r in runs)
        row["worst_ttft"] = max(r["ttft95"] for r in runs)
        row["tps_delta"] = 100 * (row["tps"] / out.get("serial", row)["tps"] - 1)
        out[name] = row
    return out


def choose(rows, gap, ttft):
    return max(
        (
            k
            for k, v in rows.items()
            if v["worst_gap"] <= gap and v["worst_ttft"] <= ttft
        ),
        key=lambda k: rows[k]["tps"],
        default=None,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    out = summarize(root)
    (root / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for k, v in out.items():
        print(k, *[round(x, 2) for x in v.values()])
