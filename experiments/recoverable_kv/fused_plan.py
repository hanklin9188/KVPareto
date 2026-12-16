"""Two-stage MILP. Bound measured prefill + 127 decode calls at fixed storage limits."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from fused_layout import ROOT, layout


def optimize(rows, selective):
    eligible = json.loads((ROOT / "selective/plans.json").read_text())["eligible"]
    compact = layout(None, "fused3")
    data = []
    for i, row in enumerate(rows):
        for x in row:
            n, k, v, d = x["layout"]
            if selective:
                if (
                    [k, v, d] != compact[i][1:]
                    or n < 128
                    or (i not in eligible and n != 256)
                ):
                    continue
            elif d or (k, v) == (16, 8):
                continue
            data.append((i, x))
    hot = np.array([i for i, x in data])
    costs = np.array([x["pack_us"] + 127 * x["decode_us"] for i, x in data])
    errors = np.array([x["delta" if selective else "projected"] for i, x in data])
    size = np.array([x["bytes"] for i, x in data]) / (3584 * 2**20)
    vec = np.array([x["vectors"] for i, x in data]) / (8192 * 28)
    cap, limit = (0.60, 0.97) if selective else (0.35, 0.55)
    constraints = [
        LinearConstraint(np.equal.outer(np.arange(28), hot).astype(float), 1, 1),
        LinearConstraint(np.stack([size, vec]), 0, [cap, limit]),
    ]

    def solve(obj):
        res = milp(
            obj,
            integrality=np.ones(len(obj)),
            bounds=Bounds(0, 1),
            constraints=constraints,
            options={"mip_rel_gap": 1.0e-7},
        )
        if not res.success:
            raise ValueError(res.message)
        picks = np.flatnonzero(res.x > 0.5)
        assert list(hot[picks]) == list(range(28))
        return {
            "layout": [data[j][1]["layout"] for j in picks],
            "capacity_ratio": size[picks].sum(),
            "vector_ratio": vec[picks].sum(),
            "cost_us": costs[picks].sum(),
            "error": errors[picks].sum(),
        }

    base = solve(errors * 1e6)
    fastest = solve(costs)
    budget = base["cost_us"] - 0.25 * (base["cost_us"] - fastest["cost_us"])
    constraints.append(LinearConstraint(costs, 0, budget + 1.0e-6))
    chosen = solve(errors * 1e6)
    assert (
        chosen["capacity_ratio"] <= cap + 1.0e-8
        and chosen["vector_ratio"] <= limit + 1.0e-8
        and chosen["cost_us"] <= budget + 0.001
    )
    chosen.update(budget_us=budget, fastest_us=fastest["cost_us"])
    return base, chosen


def plans(rows):
    baseline, tight = optimize(rows, False)
    _, select = optimize(rows, True)
    return {"quality_tight": baseline, "gpu_tight": tight, "gpu_select": select}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    result = plans(json.loads((out / "fused_grid.json").read_text())["rows"])
    (out / "gpu_plans.json").write_text(json.dumps(result, indent=2) + "\n")
    for mode, p in result.items():
        print(mode, {k: v for k, v in p.items() if k != "layout"})
