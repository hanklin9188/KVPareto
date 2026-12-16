"""Matched held-out decode trials and diagnostics of KL ranking."""

import json
import math
import statistics
from pathlib import Path
from time import perf_counter

import torch

from cache import Geometry
from depth import MENU, STEPS, N, digest, setup
from scale import BatchDecode, batch_pack, build
from unified import check_queue, metadata


def make_cache(dense, geos, heads, plan):
    packed, routes = [], {}
    for i, ((k, v), opt) in enumerate(zip(dense, plan, strict=True)):
        base, rank, budget = MENU[opt]
        if rank:
            c = batch_pack(k, v, geos[i], base, rank)
            if budget:
                routes[i] = metadata(c, v, heads[i])
            packed.append(c)
        else:
            packed.append((k, v))
    return packed, routes


def teacher(engine, ids, ref=None):
    start = ids.shape[1] - 1 - STEPS
    engine.position.fill_(start)
    losses, tops, logprobs, kl, work = [], [], [], [], []
    readers = [r for *_, r in engine.caches if r and r.budget]
    for j in range(STEPS):
        engine.token.copy_(ids[:, start + j : start + j + 1])
        engine.graph.replay()
        lp = engine.logits.float().log_softmax(-1)
        losses.append(-lp.gather(1, ids[:, start + j + 1 : start + j + 2]))
        tops.append(engine.token.clone())
        if ref is None:
            logprobs.append(lp)
        else:
            kl.append((ref[j].exp() * (ref[j] - lp)).sum(-1))
        if readers:
            work.append(torch.stack([r.counts for r in readers]))
            if j in (0, 64, 127):
                for r in readers:
                    if r.mode == "utility":
                        check_queue(r)
    scores = {
        "nll": torch.cat(losses, 1).mean().item(),
        "kv": engine.bytes,
        "workspace": engine.workspace,
        "samples": [],
    }
    if work:
        w = torch.stack(work)
        scores["work_histogram"] = torch.bincount(w.flatten().long()).tolist()
        scores["mean_corrections"] = w.float().mean().item()
    return scores, torch.cat(tops, 1), torch.stack(logprobs if ref is None else kl)


def trial(ids, model, heads, old_geo, new_geo, plans):
    b = len(ids)
    dense, old = build(model, ids, old_geo, plans["original"])
    matched, routes = make_cache(dense, new_geo, heads, plans["original"])
    selected, selected_routes = make_cache(dense, new_geo, heads, plans["unified"])
    paths = {
        "dense": (dense, None),
        "original": (old, None),
        "geometry": (matched, None),
        "routed": (matched, routes),
        "unified": (selected, selected_routes),
    }
    engines = {
        name: BatchDecode(model, caches, plans[name], b, ids.shape[1] - 1, routes=route)
        for name, (caches, route) in paths.items()
    }
    return measure(engines, ids)


def measure(engines, ids):
    b = len(ids)
    results = {}
    ref = None
    for name, engine in engines.items():
        scores, top, value = teacher(engine, ids, ref)
        if name == "dense":
            ref, baseline = value, top
        else:
            scores["kl"] = value.mean().item()
            scores["token_kl"] = value.T.tolist()
        scores["agreement"] = (top == baseline).float().mean().item()
        results[name] = scores
        engine.generate(ids)
    names = list(engines)
    for i in range(len(names)):
        for name in names[i:] + names[:i]:
            torch.cuda.synchronize()
            start = perf_counter()
            engines[name].generate(ids)
            torch.cuda.synchronize()
            results[name]["samples"].append(b * STEPS / (perf_counter() - start))
    for s in results.values():
        s["tps"] = statistics.median(s["samples"])
    return {"hashes": [digest(row) for row in ids], "scores": results}


@torch.inference_mode()
def main():
    args, model, read = setup(long_context=True)
    folder = args.out
    fit = torch.load(folder / "fit.pt", weights_only=True)
    old = [Geometry(**g) for g in fit["geos"]]
    new = [
        Geometry(**g) for g in torch.load(folder / "metric_geo.pt", weights_only=True)
    ]
    sel = json.loads((folder / "allocation.json").read_text())["plan"]
    prev = json.loads(
        (Path(__file__).parent / "results/depth/decode.json").read_text()
    )["plans"]["adaptive"]
    plans = {
        "dense": [0] * 28,
        "original": prev,
        "geometry": prev,
        "routed": prev,
        "unified": sel,
    }
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "plans": plans,
        "trials": [],
    }
    skip = 167000 if args.long else 116000
    n, count = (2 * N, 4) if args.long else (N, 5)
    ids = read("test", skip + count * (n + 1))[skip:].view(count, n + 1)
    report["context"] = n
    for batch in (ids,) if args.long else (ids[:1], ids[1:]):
        result = trial(batch, model, fit["heads"], old, new, plans)
        report["trials"].append(result)
        for name, s in result["scores"].items():
            print(
                name,
                s["tps"],
                math.exp(s["nll"]),
                s["agreement"],
                s.get("kl"),
                s.get("mean_corrections"),
                flush=True,
            )
        (folder / ("long.json" if args.long else "comparison.json")).write_text(
            json.dumps(report, indent=2)
        )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
