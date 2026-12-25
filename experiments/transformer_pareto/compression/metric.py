"""Fit a low-rank positive metric from sampled downstream score gradients."""

import torch
from torch.nn import functional as F

from compression.layout import fit
from evaluation.data import OUT, ids
from search.allocate import allocate


def fit_metric(h, g, w, rank=16):
    # g collects d log p(y|x)/d residual. Project its second moments.
    h, g, w = h.float(), g.float(), w.float()
    _, _, v = torch.pca_lowrank(g, q=rank, center=False, niter=4)
    targets = (g @ v).square()
    # Ridge head predicts c(h)^2 using a random projection and a constant.
    a = torch.randn(h.shape[1], 64, device=h.device) / h.shape[1] ** 0.5
    x = F.pad(F.normalize(h @ a, dim=1), (0, 1), value=1)
    beta = torch.linalg.solve(
        x.T @ x + torch.eye(x.shape[1], device=h.device), x.T @ targets
    )
    local = (x @ beta).clamp_min(0)
    factors = (w.T @ v).square()
    base = 1e-3 * g.square().mean() * w.square().sum(0)
    return (
        {"basis": v, "projection": a, "beta": beta},
        base + (targets.mean(0) @ factors.T),
        base + local @ factors.T,
    )


def weighted(z, weights, count):
    score = (z.square() * weights).mean(0)
    order = score.argsort()
    drop, keep = order[:count], order[count:].sort().values
    s = weights.expand_as(z)[:, drop]
    a, b = z[:, keep], z[:, drop]
    cross = (s * b).T @ a
    denom = (s.T @ a.square()).clamp_min(1e-20)
    dest = (cross.square() / denom).argmax(1)
    alpha = (cross / denom).gather(1, dest[:, None]).flatten()
    return keep, drop, dest, alpha


def main():
    import os

    from transformers import AutoModelForCausalLM

    torch.manual_seed(17)
    bank = torch.load(OUT / "bank.pt", weights_only=True)
    layer = allocate(bank, 1).index(128)
    model = (
        AutoModelForCausalLM.from_pretrained(
            os.environ["LARGE"], dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .cuda()
    )
    model.requires_grad_(False)
    mlp = model.model.layers[layer].mlp
    cache = {}

    def record(m, args, out):
        cache["h"] = args[0].detach()
        cache["res"] = out.requires_grad_()

    def capture(m, args):
        cache["z"] = args[0].detach()

    mlp.register_forward_hook(record)
    mlp.down_proj.register_forward_pre_hook(capture)
    hs, zs, gs = [], [], []
    for row in torch.tensor(ids("train", 2048), device="cuda").view(8, 256):
        logits = model(row[None], use_cache=False).logits[0].float()
        logp = logits.log_softmax(-1)
        sample = torch.multinomial(logp.detach().exp(), 1)
        (grad,) = torch.autograd.grad(logp.gather(1, sample).sum(), cache["res"])
        hs.append(cache["h"][0])
        zs.append(cache["z"][0])
        gs.append(grad[0])
    w = mlp.down_proj.weight.float()
    h, z, g = [torch.cat(t).float() for t in [hs, zs, gs]]
    head, static, dynamic = fit_metric(h[:1024], g[:1024], w)
    layouts = {"neutral": fit(z, w.norm(dim=0), 128, "output")[0]}
    # All three alternatives use the same first 1,024 tokens and fixed layer.
    for name, s in [("static", static), ("dynamic", dynamic[:1024])]:
        layouts[name] = weighted(z[:1024], s, 128)
    torch.save({"layer": layer, "head": head, "layouts": layouts}, OUT / "metric.pt")


if __name__ == "__main__":
    main()
