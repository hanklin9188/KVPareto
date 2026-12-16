"""Print results using Python's standard library only."""

import json
import math
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
allocation = json.loads((root / "allocation.json").read_text())
plan = allocation["plan"]
assert len(plan) == 28
print("Plan", plan)
print(
    "Calibration RMS",
    math.sqrt(
        statistics.mean(
            row[idx]["error"] ** 2
            for row, idx in zip(allocation["rows"], plan, strict=True)
        )
    ),
)
seen = {allocation["train"], allocation["validation"]}
for filename in ["comparison.json", "long.json"]:
    report = json.loads((root / filename).read_text())
    assert report["plans"]["unified"] == plan
    for trial in report["trials"]:
        b = len(trial["hashes"])
        assert not seen.intersection(trial["hashes"])
        seen.update(trial["hashes"])
        scores = trial["scores"]
        print(
            filename,
            b,
            "tps, speedup %, KV MiB, workspace MiB, PPL, agreement %, KL, corrections",
        )
        for name, s in scores.items():
            if name != "dense":
                assert math.isclose(
                    s["kl"],
                    statistics.mean(v for row in s["token_kl"] for v in row),
                    rel_tol=1e-5,
                )
            assert (
                len(s["samples"]) == 5 and statistics.median(s["samples"]) == s["tps"]
            )
            print(
                name,
                *(
                    round(v, 6)
                    for v in (
                        s["tps"],
                        100 * (s["tps"] / scores["dense"]["tps"] - 1),
                        s["kv"] / 2**20,
                        s["workspace"] / 2**20,
                        math.exp(s["nll"]),
                        100 * s["agreement"],
                        s.get("kl", 0),
                        s.get("mean_corrections", 0),
                    )
                ),
            )
test = json.loads((root / "interventions.json").read_text())
assert test["hash"] not in seen
rows = [entry["spearman"] for entry in test["layers"].values()]
for name, values in zip(test["columns"][:-1], zip(*rows), strict=True):
    print(name, statistics.mean(values))
