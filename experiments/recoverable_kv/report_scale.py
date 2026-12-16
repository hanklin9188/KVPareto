"""Report medians plus the range of paired speedups across timing rounds."""

import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
for trial in report["trials"]:
    scores = trial["scores"]
    print(trial["batch"], trial["context"])
    for name, item in scores.items():
        baseline = scores["dense"]
        ratios = [
            a / b for a, b in zip(item["samples"], baseline["samples"], strict=True)
        ]
        print(
            name,
            *(
                round(x, 4)
                for x in (
                    item["tps"],
                    item["tps"] / baseline["tps"],
                    min(ratios),
                    max(ratios),
                    item["kv_bytes"] / 2**20,
                    item["workspace"] / 2**20,
                    item["ppl"],
                    item["agreement"],
                    item.get("split_agreement", 1),
                    item.get("max_nll_difference", 0),
                )
            ),
        )
