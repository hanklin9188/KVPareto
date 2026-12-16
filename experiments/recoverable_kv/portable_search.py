"""Exact finite-catalogue MILP with context-level stress checks and held-out replay."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).parent / "results/portable"
NAMES = {"llama": "LLAMA", "smol": "SMOL", "qwen": "MODEL"}
MODES = ("k8v8", "k8v4", "k4v8", "k4v4")
LIMITS = np.array([math.log1p(0.005), 0.002])
CAP = 0.60


def read(p):
    return json.loads(p.read_text())


def save(p, d):
    p.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def timing(folder, mode):
    t = read(folder / f"serving_8192_4_{mode}.json")
    assert (t["mode"], t["batch"], t["length"]) == (mode, 4, 8192)
    assert t["capture_s"] > 0 and len(t["samples"]) == 4
    for name, v in t["median"].items():
        assert v == median(r[name] for r in t["samples"][1:])
    for r in t["samples"]:
        assert math.isclose(r["tps"] * r["total_s"], 512)
    return {
        **t["median"],
        "bytes": t["kv_bytes"],
        "scratch": t["reader_workspace_bytes"],
    }


def quality(folder, mode, count, length=8192):
    rows = []
    for j in range(count):

        def load(key, idx=j):
            return read(folder / f"block{idx}/native_{length}_{key}.json")

        a, b = load(mode), load("dense")
        assert a["hash"] == b["hash"] and a["mode"] == mode and b["kl"] == 0
        kl = np.asarray(a["token_kl"])
        assert (
            kl.shape == (4, 128)
            and np.isfinite(kl).all()
            and math.isclose(float(kl.mean()), a["kl"], abs_tol=1e-9)
        )
        per_request = kl.mean(1)
        rows.append(
            {
                "hash": a["hash"],
                "ppl": a["ppl"],
                "nll_delta": math.log(a["ppl"] / b["ppl"]),
                "kl": a["kl"],
                "loo_kl": float(((per_request.sum() - per_request) / 3).max()),
                "top1": a["agreement"],
            }
        )
    assert len({r["hash"] for r in rows}) == count

    def avg(f):
        return sum(r[f] for r in rows) / count

    return {
        "batches": rows,
        "ppl": math.exp(sum(math.log(r["ppl"]) for r in rows) / count),
        "delta_pct": 100 * math.expm1(avg("nll_delta")),
        "kl": avg("kl"),
        "top1": avg("top1"),
        "worst_pct": 100 * math.expm1(max(r["nll_delta"] for r in rows)),
        "max_kl": max(r["kl"] for r in rows),
        "stress_kl": max(r["loo_kl"] for r in rows),
    }


def bounds(q, gate):
    if gate == "mean":
        return np.array([math.log1p(q["delta_pct"] / 100), q["kl"]])
    return np.array(
        [
            max(r["nll_delta"] for r in q["batches"]),
            q["stress_kl"] if gate == "stress" else q["max_kl"],
        ]
    )


def select(costs, measure, gate="stress", capacity=CAP):
    # No monotonicity assumption. Exclude exactly the failing point.
    if (
        gate not in ("mean", "batch", "stress")
        or not math.isfinite(capacity)
        or capacity <= 0
    ):
        raise ValueError("Invalid quality gate or capacity")
    budget = capacity * costs["dense"]["bytes"]
    times = np.array([costs[m]["total_s"] for m in MODES])
    sizes = np.array([costs[m]["bytes"] for m in MODES])
    available = np.ones(len(MODES))
    trace = []
    while True:
        res = milp(
            times,
            integrality=np.ones(len(MODES)),
            bounds=Bounds(0, available),
            constraints=[
                LinearConstraint(np.ones(len(MODES)), 1, 1),
                LinearConstraint(sizes / budget, 0, 1),
            ],
            options={"mip_rel_gap": 0},
        )
        if res.status == 2:
            assert not np.any((sizes <= budget) & (available > 0))
            return {"winner": None, "trace": trace}
        if not res.success:
            raise ValueError(res.message)
        i = int(res.x.argmax())
        assert (
            available[i]
            and sizes[i] <= budget
            and times[i] == times[(available > 0) & (sizes <= budget)].min()
        )
        key = MODES[i]
        values = bounds(measure(key), gate)
        if not np.isfinite(values).all():
            raise ValueError("Missing calibration")
        trace.append({"mode": key, "bounds": values.tolist()})
        if np.all(values <= LIMITS):
            return {"winner": key, "trace": trace}
        available[i] = 0


def decision(folder):
    costs = {m: timing(folder, m) for m in ("dense", *MODES)}
    return {
        gate: select(costs, lambda key: quality(folder, key, 2), gate)
        for gate in ("mean", "batch", "stress")
    }


def run(out):
    for name in NAMES:
        choices = decision(out / name / "validation")
        print(name, choices, flush=True)
        save(out / name / "locked.json", choices)
    for name, env in NAMES.items():
        folder = out / name / "test"
        folder.mkdir(exist_ok=True)
        winner = read(out / name / "locked.json")["stress"]["winner"]
        for mode in ("dense", winner):
            if mode is None:
                continue
            subprocess.run(
                [
                    sys.executable,
                    "serve_bench.py",
                    os.environ[env],
                    os.environ["DATA"],
                    folder,
                    mode,
                    "--quality",
                    "--native-split",
                    "test",
                    "--portable-audit",
                ],
                check=True,
            )


if __name__ == "__main__":
    run(Path(os.environ["OUT"]))
