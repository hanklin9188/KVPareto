"""Lock candidate shapes on validation only, then verify exact graphs on GPU."""

import os
import subprocess
import sys
from pathlib import Path

from execution_select import gate, quality, read, save, summarize


def audit(root, report):
    checked = {}
    for key in set(report["choices"].values()):
        if key is None:
            continue
        row = report["grid"][key]
        mode = row["mode"]
        path = root / "ablation" / mode if row["b"] == 4 else root / "verify" / key
        d = read(path / "run.json")
        assert (d["mode"], d["b"], d["w"]) == (mode, row["b"], row["w"])
        for split in ["validation", "test"]:
            assert d[split] == quality(path / split, mode, 2)
        checked[key] = {
            k: {
                **{
                    field: d[k][field]
                    for field in ["ppl", "kl", "worst_pct", "stress_kl"]
                },
                "pass": gate(d[k]),
            }
            for k in ("validation", "test")
        }
    return checked


def main(root):
    report = summarize(root)
    lock = root / "choices.json"
    if lock.exists():
        if report["choices"] != read(lock):
            raise ValueError("Grid changed after locking")
    else:
        save(lock, report["choices"])
    for key in dict.fromkeys(report["choices"].values()):
        if key is None:
            continue
        row = report["grid"][key]
        print(key, flush=True)
        if row["b"] != 4 and not (root / "verify" / key / "run.json").exists():
            subprocess.run(
                [
                    sys.executable,
                    "execution_trial.py",
                    row["mode"],
                    str(row["b"]),
                    str(row["w"]),
                ],
                check=True,
            )
    save(root / "verification.json", audit(root, report))
    save(root / "summary.json", report)


if __name__ == "__main__":
    main(Path(os.environ["OUT"]))
