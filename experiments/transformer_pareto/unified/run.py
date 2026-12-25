"""Calibrate on train, search with native validation feedback, freeze before test."""

import json
import os
import subprocess
import sys
from statistics import median

import numpy as np
import torch

from evaluation.data import OUT
from evaluation.worker import main as worker
from search.choose import solve, stats
from unified.geometry import grams
from unified.layouts import families, label, plan
from unified.optimizer import design, evaluate, propose
from unified.report import publish


def save(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False))
    tmp.replace(p)


def execute(*args):
    subprocess.run([sys.executable, *args], check=True)


def study(mode, batch, rounds, budget, ttft):
    blocks = families(mode)
    keys, _, _ = design(blocks)
    folder = OUT / f"validation-b{batch}-{mode}"
    folder.mkdir(exist_ok=True)

    def measure(names, split="validation"):
        path = OUT / f"{split}-b{batch}-{mode}" / (label(names) + ".json")
        if not path.exists():
            print(split, batch, label(names), flush=True)
            execute("unified/run.py", "worker", mode, str(batch), split, *names)
        r = json.loads(path.read_text())
        if (
            r["plan"] != plan(names, blocks)
            or r["name"] != label(names)
            or r["split"] != split
            or r["batch"] != batch
            or r["full"] != (mode == "full")
        ):
            raise ValueError(path)
        base = json.loads((path.parent / "bf16.json").read_text())
        if base["signature"] != r["signature"]:
            raise ValueError("Inputs differ")
        r.update(stats(r, base))
        r["seconds"] = median(t["seconds"] for t in r["runs"])
        r["passes"] = solve({r["name"]: r}, budget, ttft) is not None
        return r

    measured = {(): measure(())}
    for k in keys:
        measured[(k,)] = measure((k,))
    g = grams(
        [torch.load(folder / f"{k}.pt", weights_only=True) for k in keys],
        [measured[(k,)]["kl"] for k in keys],
    )
    g = {"additive": np.diag(np.diag(g["fisher"])), **g}
    np.savez(folder / "geometry.npz", keys=keys, **g)
    g = {"no_feedback": None, **g}
    history = []

    def trial(names, source):
        if names in measured:
            return
        guesses = {
            method: evaluate(blocks, measured, matrix, names)
            for method, matrix in g.items()
        }
        actual = measure(names)
        measured[names] = actual
        history.append(
            {
                "name": label(names),
                "source": source,
                "predicted": guesses,
                "observed": actual["robust_kl"],
                "passed": actual["passes"],
            }
        )
        save(folder / "feedback.json", history)

    for names in [
        ("qc7", "mlp8"),
        ("qc7", "attention8"),
        ("mlp8", "attention8"),
        ("qc7", "head8"),
        ("qc7", "metric_neutral"),
        ("qc7", "metric_static"),
        ("qc7", "metric_dynamic"),
    ]:
        trial(names, "paired")
    for i in range(rounds):
        proposals = {}
        for method, matrix in g.items():
            names = propose(blocks, measured, matrix, budget, ttft)
            if names:
                proposals.setdefault(names, []).append(method)
        if not proposals:
            break
        for names, methods in proposals.items():
            trial(names, f"round {i + 1} " + "/".join(methods))
    winner = solve({label(k): r for k, r in measured.items()}, budget, ttft)
    selection = OUT / f"frozen-b{batch}.json"
    decision = {"winner": winner, "candidates": [label(k) for k in measured]}
    if selection.exists() and json.loads(selection.read_text()) != decision:
        raise ValueError("Frozen search changed. Use a fresh OUT.")
    save(selection, decision)
    # Evaluate the frozen pool for diagnostic ablations. Never select on test.
    test = {k: measure(k, "test") for k in measured}
    publish(OUT, batch, winner, measured, test, history)
    print("Frozen validation choice:", winner, flush=True)


def main():
    if sys.argv[1] == "worker":
        _, _, mode, b, split, *names = sys.argv
        worker(
            label(names),
            split,
            int(b),
            mode == "full",
            plan(names, families(mode)),
            collect=split == "validation" and len(names) <= 1,
        )
        return
    mode = sys.argv[1]
    if mode not in ("quick", "full"):
        raise ValueError(mode)
    rounds = int(os.getenv("ROUNDS", "3"))
    budget = float(os.getenv("BUDGET", "16000"))
    ttft = float(os.getenv("TTFT", "10000"))
    batches = [int(b) for b in os.getenv("BATCHES", "1").split()]
    if not batches or not set(batches) <= {1, 4, 8} or rounds < 0:
        raise ValueError("Check batches or rounds")
    config = {
        "mode": mode,
        "rounds": rounds,
        "budget": budget,
        "ttft": ttft,
        "model": os.environ["LARGE"],
        "data": os.environ["DATA"],
        "blocks": families(mode),
    }
    p = OUT / "protocol.json"
    if p.exists() and json.loads(p.read_text()) != config:
        raise ValueError("Changed protocol. Use a new OUT")
    if not p.exists() and any(OUT.glob("*-b*")):
        raise ValueError("Use a dedicated unified OUT")
    save(p, config)
    for stage, path in [
        ("calibrate", "activations"),
        ("fit", "bank"),
        ("metric", "metric"),
    ]:
        if not (OUT / (path + ".pt")).exists():
            execute("compression/" + stage + ".py")
    for batch in batches:
        study(mode, batch, rounds, budget, ttft)


if __name__ == "__main__":
    main()
