"""Select a graph and kernel from measured cohorts. Validation is mandatory."""

import sys
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from portable_search import quality, read, save

ROOT = Path(__file__).parent / "results/execution"
MODES = ("dense", "qc", "qc7", "rope", "scaled", "int8", "scaled_rope", "joint")


def metrics(d):
    b, w = d["b"], d["w"]
    samples = d["samples"][1:]
    assert len(samples) == 3 and b % w == 0
    gaps = []
    for r in samples:
        first, steps = r["ttft_ms"], r["step_ms"]
        assert len(first) == b // w and len(steps) == 127
        assert np.isclose(r["tps"] * r["seconds"], b * 128)
        assert np.isclose(r["decode_tps"] * sum(steps), b * 127000)
        # Earlier waves wait for later prefill waves before token two.
        gaps.extend(first[-1] - t + steps[0] for t in first)
        gaps.extend(steps[1:] * (b // w))

    def mid(k):
        return median(x[k] for x in samples)

    return {
        "mode": d["mode"],
        "b": b,
        "w": w,
        "tps": mid("tps"),
        "decode": mid("decode_tps"),
        "ttft": float(np.percentile([s["ttft_ms"] for s in samples], 95)),
        "gap95": float(np.percentile(gaps, 95)),
        "gap_max": max(gaps),
        "kv_mib": d["kv"] / 2**20,
        "reserved_gib": d["peak_reserved"] / 2**30,
    }


def gate(q):
    return q["worst_pct"] <= 0.5 and q["stress_kl"] <= 0.002


def select(rows, ttft=4500, gap=25, memory=14, max_stall=None):
    if not rows:
        return None
    keys = list(rows)
    limits = np.array(
        [ttft, gap, memory, 0.5, 0.002] + ([] if max_stall is None else [max_stall])
    )
    costs = np.array(
        [
            [r["ttft"], r["gap95"], r["reserved_gib"], r["worst_pct"], r["stress_kl"]]
            + ([] if max_stall is None else [r["gap_max"]])
            for r in rows.values()
        ]
    )
    tps = np.array([r["tps"] for r in rows.values()])
    if (
        not np.isfinite(costs).all()
        or not np.isfinite(tps).all()
        or not np.all(limits > 0)
    ):
        raise ValueError("Invalid measurements or limits")
    valid = (costs <= limits).all(1)
    n = len(rows)
    sol = milp(
        -tps,
        integrality=np.ones(n),
        bounds=Bounds(0, valid.astype(float)),
        constraints=[
            LinearConstraint(np.ones(n), 1, 1),
            LinearConstraint((costs / limits).T, -np.inf, 1),
        ],
        options={"mip_rel_gap": 0},
    )
    if not valid.any():
        assert sol.status == 2
        return None
    assert sol.success and tps[sol.x.argmax()] == max(tps[valid])
    return keys[sol.x.argmax()]


def summarize(root):
    ab = {}
    grid = {}
    errors = {}
    for mode in MODES:
        folder = root / "ablation" / mode
        d = read(folder / "run.json")
        assert d["mode"] == mode
        row = metrics(d)
        for split in ("validation", "test"):
            q = quality(folder / split, mode, 2)
            assert q == d[split]
            row[split] = {
                key: q[key] for key in ("ppl", "kl", "worst_pct", "stress_kl")
            }
            row[split]["pass"] = gate(q)
        ab[mode] = row
    for path in sorted(root.glob("*/run.json")):
        d = read(path)
        if "capacity_error" in d:
            errors[path.parent.name] = d["capacity_error"]
            continue
        grid[path.parent.name] = metrics(d)
    for k, row in ab.items():
        if k not in ("dense", "qc"):
            grid[f"{k}_4_4"] = metrics(read(root / "ablation" / k / "run.json"))
    for row in grid.values():
        q = ab[row["mode"]]["validation"]
        row.update(worst_pct=q["worst_pct"], stress_kl=q["stress_kl"])
    choices = {
        name: select(grid, **opts)
        for name, opts in [
            ("short", {"ttft": 1500}),
            ("balanced", {"ttft": 3000}),
            ("bulk", {}),
            ("no_stall", {"max_stall": 100}),
        ]
    }
    return {"ablation": ab, "grid": grid, "errors": errors, "choices": choices}


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    report = summarize(root)
    print(report["choices"])
    save(root / "summary.json", report)
