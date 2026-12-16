"""Use an existing timing grid, measuring native quality only as candidates are queried."""

import os
import subprocess
import sys
from pathlib import Path

from portable_search import MODES, NAMES, ROOT, quality, save, select, timing


def calibrate(grid, folder, launch):
    costs = {m: timing(grid, m) for m in ("dense", *MODES)}
    launch("dense")

    def measure(key):
        launch(key)
        return quality(folder, key, 2)

    return select(costs, measure)


def main(name):
    out = Path(os.environ["OUT"]) / name
    out.mkdir(parents=True, exist_ok=True)

    def launch(mode):
        subprocess.run(
            [
                sys.executable,
                "serve_bench.py",
                os.environ[NAMES[name]],
                os.environ["DATA"],
                out,
                mode,
                "--quality",
                "--native-split",
                "validation",
            ],
            check=True,
        )

    result = calibrate(ROOT / name / "validation", out, launch)
    save(out / "lazy.json", result)


if __name__ == "__main__":
    main(sys.argv[1])
