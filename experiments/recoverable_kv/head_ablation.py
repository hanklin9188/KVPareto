"""Freeze all costs, candidates and limits. Remove only the Metric Head term."""

import json
import sys
from pathlib import Path

from mixed_plan import solve
from predictive_plan import BASE, FIELDS, costs, metrics


def compare(root):
    rows = costs(root)
    limit = json.loads((root / "guarded.json").read_text())["epsilon"]
    result = {}
    for name, epsilon in (("compact", None), ("risk_matched", limit)):
        pair = {}
        for objective in ("max", "projected"):
            plan = solve(rows, 0.60, 0.78, objective, epsilon=epsilon)
            plan.update(objective=objective, epsilon=epsilon, **metrics(rows, plan))
            pair[objective] = plan
        pair["changed_layers"] = [
            i
            for i in range(len(rows))
            if any(pair["max"][f][i] != pair["projected"][f][i] for f in FIELDS)
        ]
        result[name] = pair
    original = json.loads((BASE / "compact.json").read_text())
    if not all(result["compact"]["max"][f] == original[f] for f in FIELDS):
        raise ValueError("Could not reproduce published Compact")
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    results = compare(root)
    (root / "head_pairs.json").write_text(json.dumps(results, indent=2))
    (root / "nohead.json").write_text(
        json.dumps(results["compact"]["projected"], indent=2)
    )
