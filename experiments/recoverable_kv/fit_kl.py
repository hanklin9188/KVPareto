"""Fit the metric to observed teacher-to-intervention KL on train only."""

import json
import shutil

import torch
from depth import N, digest, setup, trace
from intervention import collect, spearman
from unified import distortion, metric_geometry


def fit(head, batches):
    q, e, y = (torch.cat(x).clone() for x in zip(*batches))
    assert torch.isfinite(y).all() and y.min() >= -1e-10
    initial = head["weight"]
    w = torch.nn.Parameter(initial.clone())
    # Keep the teacher basis fixed. Fit a positive scalar per layer as well.
    with torch.no_grad():
        ratio = y.mean() / distortion(head, q, e).sum(-1).mean().clamp_min(1e-20)
    bias = torch.nn.Parameter(ratio.log())
    opt = torch.optim.AdamW([w, bias], lr=0.0003, weight_decay=0)
    for _ in range(50):
        pred = distortion(dict(head, weight=w), q, e).sum(-1) * bias.exp()
        loss = (pred.clamp_min(1e-10).log() - y.clamp_min(1e-10).log()).square().mean()
        loss += 0.1 * (w - initial).square().mean() / initial.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(
        head, weight=w.detach(), scale=head["scale"] * (bias.detach() * 0.5).exp()
    )


def main():
    args, model, read = setup()
    dest = args.out
    src = dest.parent / "unified"
    if dest.resolve() == src.resolve():
        raise ValueError("Use a separate output directory alongside unified")
    data = torch.load(src / "fit.pt", weights_only=True)
    ids = read("train", 5 * N + 4 * (N + 1))
    blocks = ids[5 * N :].view(4, N + 1)
    rows = [collect(src, model, x[None], True) for x in blocks]
    test = read("test", 158000 + N + 1)[158000:]
    held = collect(src, model, test[None], True)
    scores = {}
    for i, (q, e, y) in held.items():
        old = data["heads"][i]
        new = fit(old, [row[i] for row in rows])
        data["heads"][i] = new
        scores[i] = [spearman(distortion(h, q, e).sum(-1), y) for h in (old, new)]
    with torch.no_grad():
        traces, _ = trace(model, ids[:N])
        geos = [
            vars(metric_geometry(h, q, v))
            for h, (_, v, q) in zip(data["heads"], traces, strict=True)
        ]
    torch.save(data, dest / "fit.pt")
    torch.save(geos, dest / "metric_geo.pt")
    shutil.copyfile(src / "allocation.json", dest / "allocation.json")
    report = {
        "train": digest(blocks),
        "test": digest(test),
        "columns": ["gradient", "kl"],
        "spearman": scores,
    }
    print(report)
    (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
