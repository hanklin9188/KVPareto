"""Joint calibration, then a six-switch cost MILP with exact feasibility cuts."""

import json
import os
import re
import zipfile
from pathlib import Path
from statistics import median

import numpy as np
import torch

from calibration import digest
from llama_calibrate import OPTIONS, ROOT, blocks, save
from qc_measure import alternatives, language
from qc_solve import COUNT, LIMITS, metrics, minimum_cover, solve_allowed, vector


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def design():
    screen = read("screen")
    assert len(screen) == 2
    costs = read("profile")["costs"]

    def price(j):
        return median(r["pack_us"] + 127 * r["decode_us"] for r in costs[j])

    available = set(range(28))
    actions = []
    for opt, count in [(3, 1), (4, 1), (2, 2), (2, 2), (1, 3), (1, 3)]:

        def risk(i, opt=opt):
            return max(
                w["scores"][f"{i}_{opt}"]["kl"] - w["scores"]["0"]["kl"] for w in screen
            )

        layers = sorted(available, key=lambda i: (risk(i), i))[:count]
        actions.append([opt, layers])
        available.difference_update(layers)
    table = {}
    for mask in range(COUNT):
        idx = [0] * 28
        for bit, (j, layers) in enumerate(actions):
            if mask >> bit & 1:
                for i in layers:
                    idx[i] = j
        table[str(mask)] = {
            "layout": [OPTIONS[j] for j in idx],
            "us": sum(map(price, idx)),
            "bytes": sum(costs[j][0]["bytes"] for j in idx),
            "vectors": sum(costs[j][0]["vectors"] for j in idx),
        }
    return actions, table


def questions(tok, indices):
    with zipfile.ZipFile(
        Path(os.environ.get("LONG_DIR", "../../artifacts/mixed")) / "long.zip"
    ) as f:
        lines = f.read("data/passage_retrieval_en.jsonl").splitlines()

    def enc(x):
        return tok.encode(x, add_special_tokens=False)

    for i in indices:
        q = json.loads(lines[i])
        parts = re.split(r"Paragraph \d+: ", q["context"])[1:]
        assert len(parts) == 30, (i, len(parts))
        ids = [tok.bos_token_id] + enc(
            "Read the paragraphs and identify the paragraph matching the summary.\n"
        )
        for j, p in enumerate(parts, 1):
            ids += enc(f"Paragraph {j}: ") + enc(p)[:220] + enc("\n")
        ids += enc("Summary: " + q["input"] + "\nThe matching paragraph is Paragraph ")
        assert 512 < len(ids) < 8192
        yield i, torch.tensor(ids, device="cuda"), int(q["answers"][0].split()[-1])


def retrieve(model, tok, ids, gs, choices):
    numbers = tok([str(i) for i in range(1, 31)], add_special_tokens=False)["input_ids"]
    assert all(len(a) == 1 for a in numbers)
    labels = torch.tensor(numbers, device="cuda").flatten()
    get = alternatives(model, ids[:-1], gs, choices)
    scores = []
    for name in ["bf16", *choices]:
        logits = model(ids[None, -1:], past_key_values=get(name), use_cache=True).logits
        scores.append(logits[0, 0, labels].argmax() + 1)
    return dict(zip(["bf16", *choices], torch.stack(scores).tolist(), strict=True))


def solve(data, actions, table):
    m = metrics(data)
    stats = [m] + [
        metrics({**data, "wiki": data["wiki"][:i] + data["wiki"][i + 1 :]})
        for i in range(len(data["wiki"]))
    ]
    worst = np.max([[vector(r[str(i)]) for i in range(COUNT)] for r in stats], axis=0)
    if not np.isfinite(worst).all():
        raise ValueError("Nonfinite calibration")
    bad = (worst > LIMITS).any(axis=1)
    winner, valid, cuts = solve_allowed(
        {**table, "tight": table["0"]}, bad, False, 0.60
    )
    if winner is None:
        raise ValueError("No feasible plan")
    result = {
        "actions": actions,
        "winner": winner,
        "feasible": valid,
        "cuts": minimum_cover(bad, cuts),
        "worst": worst.tolist(),
        "metrics": m,
        "costs": {
            k: {x: v for x, v in row.items() if x != "layout"}
            for k, row in table.items()
        },
        "layout": table[winner]["layout"],
    }
    save("decision", result)
    return winner


def evaluate(model, tok, gs, phase):
    actions, table = design()
    if phase == "cal":
        rows = blocks(tok, "validation", 8)[2:]
        indices = range(24, 40)
    elif phase == "test":
        winner = read("decision")["winner"]
        table = {i: table[i] for i in ("0", winner)}
        assert table[winner]["layout"] == read("decision")["layout"]
        rows = blocks(tok, "test", 20)[8:]
        indices = range(40, 72)
    else:
        raise ValueError(phase)
    data = {"wiki": [], "retrieval": []}
    for ids in rows:
        data["wiki"].append(language(model, ids, gs, table))
        print(phase, "wiki", len(data["wiki"]), flush=True)
        save(phase, data)
    torch.cuda.empty_cache()
    for i, ids, gold in questions(tok, indices):
        answers = retrieve(model, tok, ids, gs, table)
        data["retrieval"].append(
            {
                "index": i,
                "hash": digest(ids),
                "length": len(ids),
                "gold": gold,
                "answers": answers,
            }
        )
        save(phase, data)
        print(phase, i, gold, answers["0"], flush=True)
    if phase == "cal":
        print("winner", solve(data, actions, table))
    else:
        print(metrics(data))


if __name__ == "__main__":
    # Recompute from raw calibration scores and timings without loading weights.
    winner = solve(read("cal"), *design())
    print("Selected mask", winner)
