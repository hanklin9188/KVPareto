"""Lock the layout using validation CUDA Graph replays before opening test data."""

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from qc_solve import COUNT, LIMITS, design, solve_allowed


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(args, split, key):
    folder = args.out / split
    folder.mkdir(exist_ok=True)
    mode = {"0": "compact", "dense": "dense"}.get(key, "qc")
    if mode == "compact":
        shutil.copytree(
            Path(__file__).parent / "results/full/compact",
            folder / "compact",
            dirs_exist_ok=True,
        )
    if mode == "qc":
        shutil.copyfile(args.out / "geometry.pt", folder / "geometry.pt")
        save(folder / "decision.json", {"robust": key})
    subprocess.run(
        [
            sys.executable,
            "serve_bench.py",
            args.model,
            args.data,
            folder,
            mode,
            "--quality",
            "--native-split",
            split,
        ],
        check=True,
    )
    bench = read(folder / f"serving_8192_4_{mode}.json")
    assert bench["capture_s"] > 0
    if key != "dense":
        assert bench["kv_bytes"] == design()[key]["bytes"]
    rows = [read(folder / f"block{j}/native_8192_{mode}.json") for j in range(2)]
    result = {"key": key, "split": split, "bench": bench, "blocks": rows}
    save(folder / f"run_{key}.json", result)
    return result


def evaluate(x, dense, compact):
    checks = []
    for a, b, c in zip(x["blocks"], dense["blocks"], compact["blocks"], strict=True):
        assert a["hash"] == b["hash"] == c["hash"]
        checks.append([math.log(a["ppl"] / min(b["ppl"], c["ppl"])), a["kl"]])
    return np.max(checks, axis=0)


def choose(table, d, query, kl_limit=LIMITS[1]):
    # Unknown native results are eligible until disproved. Offline retrieval is required.
    bad = np.array([str(i) not in d["stable"] for i in range(COUNT)])
    allow = "tight" in d["stable"]
    trace = []
    while True:
        key, _, _ = solve_allowed(table, bad, allow, 0.60)
        if key is None:
            return None, trace
        bounds = np.asarray(query(key))
        if bounds.shape != (2,) or not np.isfinite(bounds).all():
            raise ValueError("Invalid native scores")
        trace.append({"key": key, "bounds": bounds.tolist()})
        if (bounds <= [LIMITS[0], kl_limit]).all():
            return key, trace
        if key == "tight":
            allow = False
        else:
            bad[int(key)] = True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--reserve",
        action="store_true",
        help="Follow the primary run with a stricter validation KL gate",
    )
    p.add_argument(
        "--confirm",
        action="store_true",
        help="Evaluate the frozen reserve on two additional batches",
    )
    args = p.parse_args()
    if args.confirm:
        key = read(args.out / "reserve.json")["winner"]
        if key is None or args.reserve:
            p.error("confirmation requires a frozen winner and a separate invocation")
        for k in dict.fromkeys(["dense", "0", key]):
            run(args, "confirm", k)
        return
    d = read(Path(__file__).parent / "results/qc/decision.json")

    def measure(split, key):
        path = args.out / split / f"run_{key}.json"
        if args.reserve and path.exists():
            return read(path)
        return run(args, split, key)

    dense, compact = [measure("validation", k) for k in ("dense", "0")]

    def query(key):
        x = compact if key == "0" else measure("validation", key)
        return evaluate(x, dense, compact)

    winner, trace = choose(design(), d, query, 0.0016 if args.reserve else LIMITS[1])
    save(
        args.out / ("reserve.json" if args.reserve else "locked.json"),
        {"winner": winner, "trace": trace},
    )
    if winner is None:
        return
    for key in dict.fromkeys(["dense", "0", d["robust"], winner]):
        measure("test", key)


if __name__ == "__main__":
    main()
