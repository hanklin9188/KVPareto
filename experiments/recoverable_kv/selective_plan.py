"""Compact-constrained allocation using calibration data alone."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def select(grid):
    # Rank by the cost of replacing 256 by 128, averaged across validation blocks.
    costs = np.mean([b["costs"] for b in grid["blocks"]], axis=0)
    layers = len(costs)
    sizes = grid["sizes"]
    m = len(sizes)
    allowed = sorted(
        (i for i, x in enumerate(grid["compact"]) if x[1:3] != [16, 16]),
        key=lambda i: costs[i, sizes.index(128)],
    )[: layers // 4]
    vectors = np.array(
        [[(2 + x[3]) * 256 + (30 - x[3]) * n for n in sizes] for x in grid["compact"]]
    )
    base = 8192 * layers
    out = {"eligible": allowed, "plans": {"compact": grid["compact"]}}
    mask = np.zeros_like(costs)
    mask[:, 0] = 1
    mask[allowed, :] = 1
    for target in [1, 3, 6]:
        res = milp(
            costs.ravel() * 1e6,
            integrality=np.ones(costs.size),
            bounds=Bounds(0, mask.ravel()),
            constraints=[
                LinearConstraint(np.repeat(np.eye(layers), m, axis=1), 1, 1),
                LinearConstraint(vectors.ravel(), 0, base * (1 - target / 100)),
            ],
            options={"mip_rel_gap": 1e-7},
        )
        if not res.success:
            raise ValueError(res.message)
        groups = [sizes[j] for j in res.x.reshape(costs.shape).argmax(1)]
        out["plans"][f"select{target}"] = [
            [n, *x[1:]] for n, x in zip(groups, grid["compact"], strict=True)
        ]
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    result = select(json.loads((folder / "grid.json").read_text()))
    (folder / "plans.json").write_text(json.dumps(result, indent=2) + "\n")
