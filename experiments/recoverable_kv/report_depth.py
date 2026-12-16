"""Summarize equal-length test windows. Keep separate runs visible."""

import json
import math
import statistics
import sys
from pathlib import Path

folder = Path(sys.argv[1])
rows = json.loads((folder / "validation.json").read_text())["rows"]
for filename in ("decode.json", "replication.json"):
    path = folder / filename
    if not path.exists():
        continue
    data = json.loads(path.read_text())
    print(filename)
    for name, plan in data["plans"].items():
        selected = [r[i] for r, i in zip(rows, plan, strict=True)]
        scores = [test["scores"][name] for test in data["tests"]]
        mean = statistics.mean
        ppl = math.exp(mean(s["nll"] for s in scores))
        tps = 1 / mean(1 / s["median_tps"] for s in scores)
        print(
            name,
            "validation RMS %.3f%%"
            % (100 * math.sqrt(mean(o["error"] ** 2 for o in selected))),
            "KV %.2f MiB" % (scores[0]["kv_bytes"] / 2**20),
            "workspace %.2f MiB" % (scores[0]["workspace"] / 2**20),
            f"PPL {ppl:.3f}",
            "agreement %.2f%%" % (100 * mean(s["agreement"] for s in scores)),
            f"tok/s {tps:.3f}",
            [round(s["median_tps"], 2) for s in scores],
        )

runs = [
    json.loads((folder / name).read_text())
    for name in ("decode.json", "replication.json")
    if (folder / name).exists()
]
if len(runs) == 2:
    tests = [t for run in runs for t in run["tests"]]
    assert len({t["hash"] for t in tests}) == len(tests)
    for name in runs[0]["plans"]:
        assert runs[0]["plans"][name] == runs[1]["plans"][name]
        scores = [t["scores"][name] for t in tests]
        print(
            "Combined",
            name,
            statistics.harmonic_mean(s["median_tps"] for s in scores),
            math.exp(statistics.mean(s["nll"] for s in scores)),
            statistics.mean(s["agreement"] for s in scores),
            statistics.mean(s["hf_agreement"] for s in scores),
        )
