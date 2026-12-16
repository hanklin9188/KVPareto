"""Use one fitted metric for representation, allocation and GPU correction."""

import json
import statistics

import torch

from benchmark import dense_attention
from cache import Geometry
from depth import MENU, PAGE, START, N, choose, digest, flash, setup, trace
from kernels import Reader
from scale import batch_pack


def distortion(head, q, e):
    coeff = q.float() @ head["weight"].T
    return (
        (coeff * (e @ head["basis"])).square().sum(-1)
        + head["eps"] * e.square().sum(-1)
    ) * head["scale"].square()


def metric_geometry(head, q, v):
    # Expected query precision per KV head. Clip the condition number for BF16.
    basis = head["basis"]
    power = (q.float() @ head["weight"].T).square().reshape(-1, 8, 2, 32).mean((0, 2))
    metric = (basis * power[:, None]) @ basis.T + head["eps"] * torch.eye(
        128, device=v.device
    )
    eig, vec = torch.linalg.eigh(metric)
    eig = torch.maximum(eig, eig[:, -1:] / 100)
    transform = (vec * eig[:, None].sqrt()) @ vec.mT
    inverse = (vec * eig[:, None].rsqrt()) @ vec.mT
    x = v.float().view(-1, PAGE, 8, 128)
    x = (x - x.mean(1, keepdim=True)).reshape(-1, 8, 128).transpose(0, 1) @ transform
    directions = torch.linalg.eigh(x.mT @ x).eigenvectors[:, :, -64:].flip(-1)
    return Geometry(
        (transform @ directions).contiguous(),
        (directions.mT @ inverse).contiguous(),
        v.float().mean(0),
        metric,
        "expected_metric",
    )


def metadata(c, v, head):
    # Score the change in squared residual, including cross terms with discarded V.
    b, n, h, d = v.shape
    p = n // PAGE
    rank = c.max_rank
    stride = 2 * PAGE * d + (p - 2) * PAGE * rank
    codes = c.payload.view(b, h, stride)[:, :, PAGE * d : -PAGE * d].reshape(
        b, h, p - 2, PAGE, rank
    )
    x = v.view(b, p, PAGE, h, d).permute(0, 3, 1, 2, 4)[:, :, 1:-1].float()

    def moments(r):
        recon = torch.einsum(
            "bhptr,hrd->bhptd", codes[..., :r].float(), c.decoder[:, :r]
        )
        err = x - (recon + c.mean[:, :, 1:-1, None, :])
        projected = (err @ head["basis"]).square().mean(3)
        floor = head["eps"] * err.square().sum(-1).mean(3, keepdim=True)
        return torch.cat((projected, floor), -1)

    f = torch.zeros(b, h, p, 33, device=v.device)
    f[:, :, 1:-1] = moments(c.base_rank) - moments(rank)
    return head["weight"], f.view(b * h, p, 33)


def check_queue(reader):
    w, f = reader.weight, reader.features
    q = reader.q.reshape(-1, 128).float()
    coeff = (q @ w.T).square()
    if reader.private:
        f = f.repeat_interleave(2, 0)
    else:
        f = f.repeat_interleave(2, 0).repeat(len(reader.q), 1, 1)
    s = ((coeff[:, None] * f[..., :32]).sum(-1) + f[..., 32]) * reader.mass.square()
    vals, idx = s.topk(reader.budget)
    expected = torch.where(vals > vals[:, :1].clamp_min(0) * 0.01, idx, -1)
    if not torch.equal(expected, reader.queue):
        raise AssertionError((expected != reader.queue).sum().item())


def time_graph(fn, flush):
    for _ in range(5):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    events = []
    for _ in range(30):
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        flush.zero_()
        a.record()
        graph.replay()
        b.record()
        events.append((a, b))
    torch.cuda.synchronize()
    assert torch.isfinite(output).all()
    return statistics.median(a.elapsed_time(b) * 1000 for a, b in events[10:])


@torch.inference_mode()
def main():
    args, model, read = setup()
    fit = torch.load(args.out / "fit.pt", weights_only=True)
    training, _ = trace(model, read("train", N))
    geos = [
        metric_geometry(head, q, v)
        for head, (_, v, q) in zip(fit["heads"], training, strict=True)
    ]
    del training
    torch.save([vars(g) for g in geos], args.out / "metric_geo.pt")
    val = read("validation", N)
    validation, _ = trace(model, val)
    lengths = torch.arange(START + 1, N + 1, device="cuda", dtype=torch.int32)
    table = torch.arange(N // PAGE, device="cuda", dtype=torch.int32)[None]
    flush = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)
    rows = []
    for i, (k, v, q) in enumerate(validation):
        head = fit["heads"][i]
        y = dense_attention(k, v, q, lengths)
        wo = model.model.layers[i].self_attn.o_proj.weight.float()
        options = [
            {
                "error": 0.0,
                "local": 0.0,
                "ratio": 1.0,
                "us": time_graph(
                    lambda q=q, k=k, v=v: flash(q[-1:], k, v, lengths[-1:], table),
                    flush,
                ),
            }
        ]
        for base, rank, budget in MENU[1:]:
            c = batch_pack(k[None], v[None], geos[i], base, rank)
            route = metadata(c, v[None], head) if budget else None
            c.k = c.k[0]
            kwargs = {"mode": "utility" if budget else "mass", "routing": route}
            reader = Reader(c, q, lengths, budget, 0.0, **kwargs)
            err = reader.run() - y
            if budget:
                check_queue(reader)
            local = (err.flatten(1) @ wo.T).norm() / (y.flatten(1) @ wo.T).norm()
            md = (distortion(head, q, err).sum() / distortion(head, q, y).sum()).sqrt()
            extra = sum(t.numel() * t.element_size() for t in route) if route else 0
            ratio = (c.memory()["persistent_cache_bytes"] + extra) / (4 * k.numel())
            # Keep output-space safeguards in addition to the metric.
            us = time_graph(
                Reader(c, q[-1:], lengths[-1:], budget, 0.0, **kwargs).run, flush
            )
            options.append(
                {
                    "error": max(md.item(), local.item()),
                    "local": local.item(),
                    "metric": md.item(),
                    "ratio": ratio,
                    "us": us,
                    "mean_pages": reader.counts.float().mean().item(),
                }
            )
        rows.append(options)
        print(i, [round(o["error"], 3) for o in options], flush=True)
    costs = [statistics.median(o["us"] for o in group) for group in zip(*rows)]
    calibrated = [[dict(o, us=t) for o, t in zip(row, costs)] for row in rows]
    plan = choose(calibrated)
    report = {
        "train": fit["train"],
        "validation": digest(val),
        "menu": MENU,
        "rows": rows,
        "costs": costs,
        "plan": plan,
    }
    print(costs, plan)
    (args.out / "allocation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
