"""Cost-ordered MILP with lazy quality checks. No exhaustive labels needed."""

import json
import os
from pathlib import Path
from statistics import mean

import numpy as np

from qc_solve import COUNT, LIMITS, design, solve_allowed


def language_bounds(rows, key):
    def scenario(windows):
        def avg(k, field):
            return mean(w["scores"][k][field] for w in windows)

        base = min(avg("bf16", "nll"), avg("0", "nll"))
        return avg(key, "nll") - base, avg(key, "kl")

    if len(rows) != 6:
        raise ValueError("Expected six calibration windows")
    return np.max(
        [scenario(rows)]
        + [scenario(rows[:i] + rows[i + 1 :]) for i in range(len(rows))],
        axis=0,
    )


def search(table, measure, capacity=0.60, limits=LIMITS):
    bad = np.zeros(COUNT, dtype=bool)
    tight = True
    trace = []
    while True:
        name, _, _ = solve_allowed(table, bad, tight, capacity)
        if name is None:
            return None, trace
        values = np.asarray(measure(name), dtype=float)
        if values.shape not in ((2,), (3,)) or not np.isfinite(values).all():
            raise ValueError("Invalid calibration")
        ok = bool(np.all(values <= limits[: len(values)]))
        if ok and len(values) != 3:
            raise ValueError("Passing language checks requires retrieval")
        trace.append(
            {
                "name": name,
                "us": table[name]["us"],
                "worst": values.tolist(),
                "passed": ok,
            }
        )
        if ok:
            return name, trace
        if name == "tight":
            tight = False
        else:
            bad[int(name)] = True


def main():
    import torch
    from transformers import AutoTokenizer

    from calibration import N, digest, setup
    from qc_measure import language, retrieval
    from retrieval_probe import CAL, probes

    args, model, read = setup()
    state = torch.load(args.out / "geometry.pt", map_location="cuda", weights_only=True)
    assert state["hash"] == digest(read("validation", N))
    gs = state["layers"]
    blocks = read("validation", 12 * (N + 1)).view(12, -1)[6:]
    tok = AutoTokenizer.from_pretrained(args.model)
    table = design()
    archive = {"wiki": [], "retrieval": []}

    def merge(kind, i, row, field):
        records = archive[kind]
        if i == len(records):
            records.append(row)
        else:
            assert records[i]["hash"] == row["hash"]
            records[i][field].update(row[field])

    @torch.inference_mode()
    def measure(name):
        print("measuring", name, flush=True)
        choices = {k: table[k] for k in dict.fromkeys(["0", name])}
        for i, ids in enumerate(blocks):
            merge("wiki", i, language(model, ids, gs, choices), "scores")
        bounds = language_bounds(archive["wiki"], name)
        if np.any(bounds > LIMITS[:2]):
            return bounds
        hits = lost = 0
        for i, (idx, ids, target) in enumerate(
            probes(Path(os.getenv("LONG_DIR", "../../artifacts/mixed")), tok, CAL)
        ):
            ids = torch.tensor(ids, device="cuda")
            ans = retrieval(model, tok, ids, target, gs, choices)
            merge("retrieval", i, dict(index=idx, **ans), "answers")
            if ans["answers"]["0"] == target:
                hits += 1
                lost += int(ans["answers"][name] != target)
            torch.cuda.empty_cache()
        if not hits or len(archive["retrieval"]) != len(CAL):
            raise ValueError("Incomplete retrieval probes")
        return [*bounds, lost / hits]

    winner, trace = search(table, measure)
    archive.update(winner=winner, trace=trace)
    (args.out / "adaptive.json").write_text(
        json.dumps(archive, indent=2, allow_nan=False) + "\n"
    )
    print(trace)


if __name__ == "__main__":
    main()
