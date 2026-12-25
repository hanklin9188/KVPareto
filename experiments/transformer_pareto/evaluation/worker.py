import hashlib
import json
import math
import os
import sys
from statistics import median

import torch
from flagship import engine, replay
from residency import native_bytes
from residency_report import window

from evaluation.data import OUT, ids


def teacher(e, prompt, gold):
    runner = e.e.model_runner
    old = runner.sampler
    logits = []

    def step(x, t):
        logits.append(x[0].detach().cpu().float())
        return torch.tensor([gold[len(logits) - 1]], device=x.device)

    runner.sampler = step
    try:
        replay(e, [[0, len(prompt), len(gold)]], prompt)
        assert len(logits) == len(gold)
        return torch.stack(logits).log_softmax(-1)
    finally:
        runner.sampler = old


def needle(e, data, i):
    tok = e.e.tokenizer
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    gold = str(100 + (i * 137 + len(data)) % 900)
    key = encode(f"\nThe special magic number for the blue lighthouse is {gold}.\n")
    end = encode(
        "\nWhat is the special magic number for the blue lighthouse?\nThe special magic number for the blue lighthouse is"
    )
    pos = [512, 2500, 4500, 6800][i % 4]
    p = data[: 8064 - len(key) - len(end)]
    prompt = p[:pos] + key + p[pos:] + end
    (space,) = encode(" ")
    pred = teacher(e, prompt, [space, space])[1].argmax().item()
    return tok.decode([pred]).strip() == gold


def main(name, split, batch, full):
    import nanovllm.engine.model_runner as mr

    from compression.apply import transform
    from search.menu import menu

    plan = menu()[name]
    folder = OUT / f"{split}-b{batch}-{'full' if full else 'quick'}"
    folder.mkdir(exist_ok=True)
    manifest = {}
    original = mr.load_model

    def load(model, path):
        original(model, path)
        manifest.update(transform(model, plan))

    mr.load_model = load
    arm = "q_off" if plan.get("kv") else "dense"
    e = engine(arm, batch)
    runner = e.e.model_runner
    assert runner.graphs and manifest
    torch.cuda.empty_cache()
    n = 8 if full else 1
    length = 128 if full else 32
    data = ids(split, 8192 * max(n, batch))
    signature = hashlib.sha256(
        json.dumps([data, os.environ["LARGE"]]).encode()
    ).hexdigest()
    rows = [[0, 8064, 128]] * batch
    for _ in range(2 if full else 1):
        replay(e, rows, data)
    torch.cuda.reset_peak_memory_stats()
    runs = [replay(e, rows, data) for _ in range(5 if full else 1)]
    peak = torch.cuda.max_memory_allocated() / 2**20
    windows = [window(r) for r in runs]
    assert all(w["active"] == batch for w in windows)
    hits = []
    scores = []
    for i in range(n):
        d = data[8192 * i : 8192 * (i + 1)]
        gold = d[8064 : 8064 + length]
        y = teacher(e, d[:8064], gold)
        ref = folder / f"teacher{i}.pt"
        if name == "bf16":
            torch.save((signature, y), ref)
        sig, x = torch.load(ref, weights_only=True)
        assert sig == signature
        scores.append(
            [
                (-y[range(length), gold]).mean().item(),
                (x.exp() * (x - y)).sum(-1).mean().item(),
                (x.argmax(1) == y.argmax(1)).float().mean().item(),
            ]
        )
        hits.append(needle(e, d, i))
    loss, kl, top = torch.tensor(scores, dtype=torch.float64).mean(0).tolist()
    result = {
        "name": name,
        "split": split,
        "batch": batch,
        "full": full,
        "plan": plan,
        "signature": signature,
        "manifest": manifest,
        "kv_mib": sum(native_bytes(e, arm)) / 2**20,
        "peak_mib": peak,
        "ppl": math.exp(loss),
        "kl": kl,
        "agreement": top,
        "windows": scores,
        "hits": hits,
        "tps": median(batch * 128 / r["seconds"] for r in runs),
        "decode": median(w["tps"] for w in windows),
        "ttft_ms": median(max(t[0] for t in r["times"]) * 1000 for r in runs),
        "runs": runs,
    }
    path = folder / f"{name}.json"
    path.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
    path.with_suffix(".tmp").replace(path)
    print(name, result["tps"], result["ppl"], kl, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "full")
