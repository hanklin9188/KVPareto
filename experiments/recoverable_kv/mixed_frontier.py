"""Offline budget sensitivity and ablations with the same measured reader table."""

import json
import sys
from collections import Counter
from pathlib import Path

from mixed_plan import solve


def frontier(folder):
    rows = json.loads((folder / "candidates.json").read_text())["rows"]
    main = json.loads((folder / "allocation.json").read_text())
    pairs = [
        (0.92, 0.96),
        (0.86, 0.92),
        (main["capacity_limit"], main["reader_limit"]),
        (0.75, 0.84),
        (0.65, 0.8),
    ]
    out = {}
    for s, t in pairs:
        d = solve(rows, s, t)
        print(s, t, Counter(d["plan"]), d["calibration_rms"])
        out[str(s)] = d
    for name in ("metric", "projected"):
        ablation = [
            [dict(item, metric=item[name], projected=item[name]) for item in row]
            for row in rows
        ]
        d = solve(ablation, *pairs[2])
        changes = [
            i
            for i in range(len(rows))
            if any(
                d[key][i] != main[key][i] for key in ("plan", "key_bits", "value_bits")
            )
        ]
        out[name + "_only"] = dict(d, changed=changes)
        print(name, changes)
    (folder / "frontier.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    frontier(Path(sys.argv[1]))
