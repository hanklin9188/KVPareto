"""Training-only channel selection and static SwiGLU surgery."""

import torch
import torch.nn.functional as F


def fit(z, norm, count, method):
    z = z.float()
    train, check = z.chunk(2)
    score = train.norm(dim=0)
    if method != "activation":
        score *= norm
    order = score.argsort()
    drop, keep = order[:count], order[count:].sort().values
    corr = F.normalize(train[:, drop], dim=0).T @ F.normalize(train[:, keep], dim=0)
    dest = corr.abs().argmax(1)
    a, b = train[:, keep[dest]], train[:, drop]
    alpha = (a * b).sum(0) / a.square().sum(0).clamp_min(1e-12)
    if method == "prune":
        alpha.zero_()
    error = check[:, drop] - check[:, keep[dest]] * alpha
    risk = (error.square().mean(0) * norm[drop].square()).sum() / (
        check.square().mean(0) * norm.square()
    ).sum().clamp_min(1e-12)
    return (keep, drop, dest, alpha), risk.item()


@torch.no_grad()
def shrink(mlp, layout):
    keep, drop, dest, alpha = layout
    gu = mlp.gate_up_proj
    down = mlp.down_proj
    w = down.weight.float()
    result = w[:, keep].contiguous()
    result.index_add_(1, dest, w[:, drop] * alpha)
    down.weight = torch.nn.Parameter(result.to(down.weight.dtype), requires_grad=False)
    gu.weight = torch.nn.Parameter(
        torch.cat([v[keep] for v in gu.weight.chunk(2)]), requires_grad=False
    )
