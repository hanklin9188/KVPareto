"""Solve a predictive quality objective under capacity, time and retrieval constraints."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mixed_plan import solve

BASE = Path(__file__).parent / "results/full"
FIELDS = ("plan", "key_bits", "value_bits", "delay_pages")


def costs(root):
    table = root / "candidates.json"
    raw = (table if table.exists() else BASE / "candidates.json").read_bytes()
    rows = json.loads(raw)["rows"]
    data = json.loads((root / "sensitivities.json").read_text())
    if data["table_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Sensitivity table and candidate layout differ")
    if not data["wiki"] or not data["retrieval"]:
        raise ValueError("Both calibration sets are required")
    fisher = np.mean([s["scores"] for s in data["wiki"]], axis=0)
    risk = np.mean(
        [np.abs(s["scores"]) / max(1.0, abs(s["margin"])) for s in data["retrieval"]],
        axis=0,
    )
    if (
        fisher.shape != risk.shape
        or fisher.shape != (len(rows), len(rows[0]))
        or not np.isfinite(fisher + risk).all()
        or (fisher < 0).any()
    ):
        raise ValueError("Invalid sensitivities")
    for i, row in enumerate(rows):
        for j, x in enumerate(row):
            x.update(predictive=float(fisher[i, j]), risk=float(risk[i, j]))
    return rows


def selected(rows, plan):
    for i, row in enumerate(rows):
        key = tuple(plan[field][i] for field in FIELDS)
        (chosen,) = [x for x in row if (x["opt"], x["k"], x["v"], x["delay"]) == key]
        yield chosen


def metrics(rows, plan):
    opts = list(selected(rows, plan))
    return {k: sum(x[k] for x in opts) for k in ("bytes", "us", "predictive", "risk")}


def search(rows, capacity, latency, epsilon=None):
    basic = solve(rows, capacity, latency, "predictive")
    safest = solve(rows, capacity, latency, "risk")
    low = metrics(rows, safest)["risk"]
    high = metrics(rows, basic)["risk"]
    if epsilon is None:
        epsilon = (low + high) / 2
    if epsilon < low - 1e-7:
        raise ValueError(
            f"Infeasible risk limit {epsilon}, minimum {low:.8g} at these budgets"
        )
    safe = solve(rows, capacity, latency, "predictive", epsilon=epsilon)
    for plan, limit in ((basic, None), (safe, epsilon)):
        plan.pop("calibration_rms")
        plan.update(
            objective="predictive",
            epsilon=limit,
            minimum_risk=low,
            **metrics(rows, plan),
        )
    return basic, safe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--capacity", type=float, default=0.60)
    p.add_argument("--latency", type=float, default=0.78)
    p.add_argument(
        "--epsilon",
        type=float,
        help="absolute normalized margin-shift budget, default midpoint of feasible improvement",
    )
    args = p.parse_args()
    rows = costs(args.folder)
    basic, safe = search(rows, args.capacity, args.latency, args.epsilon)
    for name, plan in (("predictive", basic), ("guarded", safe)):
        (args.folder / f"{name}.json").write_text(
            json.dumps(plan, indent=2, allow_nan=False)
        )
        print(name, plan)
    print("compact", metrics(rows, json.loads((BASE / "compact.json").read_text())))


if __name__ == "__main__":
    main()
