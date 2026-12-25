"""Aligned last residual stream and sampled logit score coordinates."""

import torch
from torch.nn.functional import normalize, pad


def observe(engine, prompt, gold):
    from evaluation.worker import teacher

    h = []

    def last(m, args):
        h.append(args[0][-1].detach().cpu().float().clone())

    handle = engine.e.model_runner.model.lm_head.register_forward_pre_hook(last)
    try:
        y = teacher(engine, prompt, gold)
    finally:
        handle.remove()
    if len(h) != len(gold):
        raise ValueError("Unaligned LM head callbacks")
    return y, torch.stack(h)


def fit(h, grad, rank=16):
    from compression.metric import fit_metric

    params, _, _ = fit_metric(h, grad, grad[:1].T, rank)
    params["static"] = (grad @ params["basis"]).square().mean(0)
    params["eps"] = grad.square().mean() * 0.001
    return params


def calibrate(e):
    from evaluation.data import ids

    d = ids("train", 8192 * 2)[8192:]
    y, h = observe(e, d[:7680], d[7680:7936])
    w = e.e.model_runner.model.lm_head.weight.detach()
    p = y.exp()
    samples = torch.multinomial(p, 1).flatten()
    grad = w[samples.to(w.device)].float() - (p.to(w.device, dtype=w.dtype) @ w).float()
    return fit(h, grad.cpu())


def features(h0, h, x, y, params):
    delta = h - h0
    proj = delta @ params["basis"]
    coeff = (
        pad(normalize(h0 @ params["projection"], dim=1), (0, 1), value=1)
        @ params["beta"]
    ).clamp_min(0)
    p = x.exp()
    diff = y - x
    sample = torch.multinomial(
        p, 128, replacement=True, generator=torch.Generator().manual_seed(817)
    )
    fisher = diff.gather(1, sample) - (diff * p).sum(1, keepdim=True)
    return {
        "residual": delta,
        "static": proj * params["static"].sqrt(),
        "dynamic": proj * coeff.sqrt(),
        "fisher": fisher,
        "eps": params["eps"],
    }


def grams(sketches, kl):
    result = {}
    raw = None
    for key in ("residual", "static", "dynamic", "fisher"):
        a = torch.stack([s[key].flatten() for s in sketches])
        g = a @ a.T
        if key in ("static", "dynamic"):
            g += sketches[0]["eps"] * raw
        if key == "residual":
            raw = g
        norm = g.diag().clamp_min(1e-20).sqrt()
        scale = torch.tensor(kl, dtype=g.dtype).clamp_min(0).sqrt() / norm
        g = g * scale[:, None] * scale[None, :]
        g.diagonal().copy_(torch.tensor(kl))
        result[key] = g.numpy().astype(float)
    return result
