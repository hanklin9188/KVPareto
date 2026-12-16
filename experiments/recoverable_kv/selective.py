"""Calibrate on validation, freeze Compact layouts, then evaluate disjoint test suffixes."""

import json
import os
import subprocess
from pathlib import Path

import torch
from transformers import AutoTokenizer

from hash_study import (
    N,
    aggregate,
    digest,
    geometry,
    labels_for,
    modes,
    outputs,
    pages,
    restore,
    retrieval,
    setup,
    trace,
    wiki,
    write,
)

SIZES = [256, 224, 192, 128]


def sensitivity(model, traces, gs, compact):
    costs = []
    for i, ((k, v, q), (_, kb, vb, delay)) in enumerate(
        zip(traces, compact, strict=True)
    ):
        stop = N - (delay + 1) * 256
        a, b = pages(k, stop), pages(v, stop)
        w = model.model.layers[i].self_attn.o_proj.weight.float()
        row = []
        for n in SIZES:
            labels = labels_for(a, b, gs[i], "guided", n)
            ck, cv, _, _ = aggregate(a, b, labels, n, kb, vb)
            y = (
                outputs(q, restore(k, ck, labels, stop), restore(v, cv, labels, stop))
                @ w.T
            )
            if n == 256:
                baseline = y
            row.append(
                (
                    (y - baseline).square().sum()
                    / baseline.square().sum().clamp_min(1e-20)
                ).item()
            )
        costs.append(row)
    return costs


@torch.inference_mode()
def main():
    args, model, read = setup()
    root = args.out
    val = read("validation", 5 * N).view(5, N)
    fit, _ = trace(model, val[0])
    gs = [geometry(k, q, 812 + i) for i, (k, v, q) in enumerate(fit)]
    del fit
    original = dict(modes(Path(__file__).parent / "results/hash"))
    compact = original["compact"]
    grid = {
        "sizes": SIZES,
        "compact": compact,
        "fit_hash": digest(val[0]),
        "blocks": [],
    }
    for ids in val[1:]:
        grid["blocks"].append(
            {
                "hash": digest(ids),
                "costs": sensitivity(model, trace(model, ids)[0], gs, compact),
            }
        )
    write(root / "grid.json", grid)
    subprocess.run(
        [
            os.environ.get("SOLVER_PYTHON", "python"),
            str(Path(__file__).with_name("selective_plan.py")),
            str(root),
        ],
        check=True,
    )
    plans = json.loads((root / "plans.json").read_text())
    print("layers", plans["eligible"], flush=True)
    cases = [("dense", original["dense"]), *plans["plans"].items()]
    blocks = read("test", 24 * (N + 1)).view(24, N + 1)[8:]
    records = []
    for ids in blocks:
        records.append(
            {"hash": digest(ids), "modes": wiki(model, ids, gs, root, cases=cases)}
        )
        write(root / "windows.json", records)
    retrieval(
        model,
        AutoTokenizer.from_pretrained(args.model),
        gs,
        root,
        cases=cases,
        indices=range(104, 136),
    )


if __name__ == "__main__":
    main()
