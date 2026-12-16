"""Counterfactual KL for one changed attention output, with identical dense history."""

import json

import torch
from cache import Geometry
from compare_metric import make_cache
from depth import START, STEPS, N, digest, setup
from scale import BatchDecode, build
from unified import distortion


def spearman(x, y):
    def ranks(t):
        return ((t[:, None] > t).sum(1) + 0.5 * (t[:, None] == t).sum(1)).double()

    return torch.corrcoef(torch.stack([ranks(x), ranks(y)]))[0, 1].item()


@torch.inference_mode()
def collect(folder, model, ids, training=False):
    heads = torch.load(folder / "fit.pt", weights_only=True)["heads"]
    geos = [
        Geometry(**g) for g in torch.load(folder / "metric_geo.pt", weights_only=True)
    ]
    plan = json.loads((folder / "allocation.json").read_text())["plan"]
    layers = [i for i, opt in enumerate(plan) if opt]
    pairs = {i: [] for i in layers}
    dense, _ = build(model, ids, geos, [0] * 28)
    packed, routes = make_cache(dense, geos, heads, plan)
    engine = BatchDecode(model, packed, plan, 1, N, routes=routes)
    active = torch.tensor(-1, device="cuda")
    records = {}

    def intervene(i, q, approx):
        if not plan[i]:
            return approx
        from depth import flash

        # The write kernel has just produced the exact current K. For the V tail,
        # copy the active token from the full-precision last packed page.
        keys, values = dense[i]
        _, payload, offsets, _ = engine.caches[i]
        offsets = offsets.view(8, -1)[:, -1]
        index = (
            offsets[:, None]
            + (engine.position % 256) * 128
            + torch.arange(128, device="cuda")
        )
        values.index_copy_(1, engine.position.long(), payload[index][None, None])
        original = flash(q, keys, values, engine.length, engine.table)
        records[i] = (q, approx, original)
        return torch.where(active == i, approx, original)

    engine.intervene = intervene
    for _ in range(3):
        engine.step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = engine.step()

    def step(j, layer):
        active.fill_(layer)
        engine.position.fill_(START + j)
        engine.token.copy_(ids[:, START + j : START + j + 1])
        graph.replay()
        return logits.double().log_softmax(-1)

    samples = {i: [] for i in layers}
    for j in range(STEPS):
        ref = step(j, -1)
        for i in layers:
            q, approx, original = records[i]
            e = approx.float() - original.float()
            head = heads[i]
            if training:
                pairs[i].append((q.float().clone(), e))
            # Earlier interventions overwrite later activations. Read all scores
            # from the unmodified replay before any substitution.
            metric = distortion(head, q, e).sum()
            fixed = (e @ head["basis"]).square().sum() + head["eps"] * e.square().sum()
            cosine = 1 - torch.nn.functional.cosine_similarity(
                original.float().flatten(), approx.float().flatten(), dim=0
            )
            samples[i].append([metric, fixed, e.square().sum(), cosine])
        for i in layers:
            changed = step(j, i)
            samples[i][-1].append((ref.exp() * (ref - changed)).sum())
        # Restore a dense KV history for every subsequent position.
        restored = step(j, -1)
        torch.testing.assert_close(restored, ref, rtol=0, atol=0)
    report = {
        "hash": digest(ids),
        "columns": ["dynamic", "static", "l2", "cosine_distance", "kl"],
        "layers": {},
    }
    for i, rows in samples.items():
        t = torch.stack([torch.stack(row) for row in rows]).cpu()
        assert torch.isfinite(t).all()
        correlations = [spearman(x, t[:, -1]) for x in t.T[:-1]]
        report["layers"][i] = {"spearman": correlations, "rows": t.tolist()}
        print(i, correlations)
    if training:
        return {
            i: (
                torch.cat(q),
                torch.cat(e),
                torch.stack([r[-1] for r in samples[i]]).float(),
            )
            for i, (q, e) in ((i, zip(*rows)) for i, rows in pairs.items())
        }
    return report


def main():
    args, model, read = setup()
    ids = read("test", 158000 + N + 1)[158000:][None]
    folder = args.out
    report = collect(folder, model, ids)
    (folder / "interventions.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
