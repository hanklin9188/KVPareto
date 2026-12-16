"""Derive alternative plans without access to the test losses."""

import json
import sys
from pathlib import Path

from mixed_plan import solve


def main(root):
    rows = json.loads((root / "candidates.json").read_text())["rows"]
    for mode, obj, cap, time in [
        ("adaptive", "max", 0.82, 0.875),
        ("metric_full", "metric", 0.82, 0.875),
        ("projected", "projected", 0.82, 0.875),
        ("compact", "max", 0.60, 0.78),
    ]:
        plan = solve(rows, cap, time, obj)
        plan["objective"] = obj
        (root / f"{mode}.json").write_text(json.dumps(plan, indent=2))
        print(mode, plan, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
