"""Copy only non-weight data and verify that summaries match original timings."""

import csv
import json
import shutil
import sys
from pathlib import Path
from statistics import median

from residency_report import window

from evaluation.data import OUT


def archive(target, tag):
    selection = OUT / f"selection-{tag}.json"
    plan = json.loads(selection.read_text())
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(selection, target / "selection.json")
    for split in ("validation", "test"):
        folder = OUT / f"{split}-{tag}"
        dest = target / split
        dest.mkdir(exist_ok=True)
        with (folder / "summary.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [r["name"] for r in rows] == plan["names"]
        for r in rows:
            path = folder / (r["name"] + ".json")
            d = json.loads(path.read_text())
            runs = d["runs"]
            assert d["split"] == split and d["name"] == r["name"]
            assert median(window(t)["tps"] for t in runs) == float(r["decode"])
            assert median(max(a[0] for a in t["times"]) * 1000 for t in runs) == float(
                r["ttft_ms"]
            )
            assert median(d["batch"] * 128 / t["seconds"] for t in runs) == float(
                r["tps"]
            )
            shutil.copyfile(path, dest / path.name)
        for file in ("summary.csv", "contrasts.csv"):
            shutil.copyfile(folder / file, dest / file)


if __name__ == "__main__":
    archive(Path(sys.argv[1]), sys.argv[2])
