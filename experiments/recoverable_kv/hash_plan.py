"""Constrain stored bytes and number of attention vectors (no latency model)."""

import json
import sys
from pathlib import Path

from mixed_plan import solve


def plans(rows):
    out = {}
    for name, capacity, vectors in [
        ("quant_only", 0.55, 1.0),
        ("joint", 0.55, 0.65),
        ("tight", 0.35, 0.55),
    ]:
        choices = [
            [
                dict(x, opt=x["groups"], us=x["vectors"])
                for x in row
                if name != "quant_only" or x["groups"] == 256
            ]
            for row in rows
        ]
        p = solve(choices, capacity, vectors)
        out[name] = {
            "groups": p["plan"],
            "k": p["key_bits"],
            "v": p["value_bits"],
            "capacity_limit": capacity,
            "vector_limit": vectors,
            "capacity_ratio": p["capacity_ratio"],
            "vector_ratio": p["reader_ratio"],
        }
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "plans.json").write_text(
        json.dumps(plans(json.loads((root / "grid.json").read_text())), indent=2)
    )
