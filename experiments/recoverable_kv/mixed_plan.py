"""Choose one configuration per layer with explicit byte and reader-time constraints."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def solve(rows, capacity, latency, objective="max", *, epsilon=None):
    n, m = len(rows), len(rows[0])
    flat = [opt for row in rows for opt in row]
    cost = np.array(
        [
            max(x["metric"], x["projected"]) if objective == "max" else x[objective]
            for x in flat
        ]
    )
    size = np.array([x["bytes"] for x in flat], float) / rows[0][0]["bytes"]
    us = np.array([x["us"] for x in flat]) / rows[0][0]["us"]
    limits = np.array([capacity, latency]) * n
    constraints = [
        LinearConstraint(np.repeat(np.eye(n), m, axis=1), 1, 1),
        LinearConstraint(np.stack([size, us]), -np.inf, limits),
    ]
    if epsilon is not None:
        risk = np.array([x["risk"] for x in flat], dtype=float)
        if (
            not np.isfinite(epsilon)
            or epsilon < 0
            or not np.isfinite(risk).all()
            or (risk < 0).any()
        ):
            raise ValueError("Expected a finite nonnegative retrieval risk and epsilon")
        constraints.append(LinearConstraint(risk, -np.inf, epsilon))
    result = milp(
        cost * 1e6,
        integrality=np.ones(n * m),
        bounds=Bounds(0, 1),
        constraints=constraints,
        options={"mip_rel_gap": 1e-6},
    )
    if not result.success:
        raise ValueError(result.message)
    indices = result.x.reshape(n, m).argmax(1)
    selected = [row[j] for row, j in zip(rows, indices, strict=True)]
    used = np.array([size @ result.x, us @ result.x])
    assert (used <= limits + 1e-5).all()
    if epsilon is not None and sum(x["risk"] for x in selected) > epsilon + 1e-7:
        raise ValueError("Selected configuration exceeds retrieval budget")
    return {
        "delay_pages": [x.get("delay", 0) for x in selected],
        "plan": [x["opt"] for x in selected],
        "key_bits": [x["k"] for x in selected],
        "value_bits": [x["v"] for x in selected],
        "capacity_limit": capacity,
        "reader_limit": latency,
        "capacity_ratio": used[0] / n,
        "reader_ratio": used[1] / n,
        "calibration_rms": float(np.sqrt(result.fun / 1e6 / n)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--capacity", type=float, default=0.82)
    p.add_argument("--latency", type=float, default=0.875)
    p.add_argument("--objective", choices=["max", "metric", "projected"], default="max")
    args = p.parse_args()
    rows = json.loads((args.folder / "candidates.json").read_text())["rows"]
    plan = solve(rows, args.capacity, args.latency, args.objective)
    plan["objective"] = args.objective
    print(plan)
    path = args.folder / (
        "allocation.json" if args.objective == "max" else args.objective + ".json"
    )
    path.write_text(json.dumps(plan, indent=2))
