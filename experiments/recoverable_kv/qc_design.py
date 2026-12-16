"""Six disjoint interventions locked before the held-out audit."""

import json
from pathlib import Path

ROOT = Path(__file__).parent / "results"
ACTIONS = [
    {i: [256, 8, 8, 0] for i in (3, 6, 8, 12, 13, 19, 24, 25)},
    {21: [256, 8, 8, 0]},
    {0: [192, 8, 8, 0], 5: [128, 8, 4, 3], 27: [192, 8, 8, 0]},
    {i: [224, 8, 8, 0] for i in (7, 10, 15, 17)},
    {i: [224, 8, 8, 0] for i in (4, 9, 18, 26)},
    {i: [224, 8, 8, 0] for i in (1, 2)},
]
COUNT = 1 << len(ACTIONS)


def design():
    compact = json.loads((ROOT / "selective/plans.json").read_text())["plans"][
        "compact"
    ]
    tight = json.loads((ROOT / "fused/gpu_plans.json").read_text())["gpu_tight"][
        "layout"
    ]
    rows = json.loads((ROOT / "fused/fused_grid.json").read_text())["rows"]
    result = {}
    for name in [str(i) for i in range(COUNT)] + ["tight"]:
        plan = compact.copy()
        if name == "tight":
            plan = tight
        else:
            for j, updates in enumerate(ACTIONS):
                if int(name) & (1 << j):
                    for i, x in updates.items():
                        plan[i] = x
        selected = []
        for options, x in zip(rows, plan, strict=True):
            (entry,) = [r for r in options if r["layout"] == x]
            selected.append(entry)
        result[name] = {
            "layout": plan,
            "bytes": sum(x["bytes"] for x in selected),
            "us": sum(x["pack_us"] + 127 * x["decode_us"] for x in selected),
            "vectors": sum(x["vectors"] for x in selected),
        }
    return result
