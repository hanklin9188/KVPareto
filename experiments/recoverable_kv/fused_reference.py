"""Materialized PyTorch oracle for the fused sketch grouping rule."""

import torch

from hash_groups import take


def reference(k, v, r, n):
    z = k.float() @ r.float()
    bits = 2 ** torch.arange(15, -1, -1, device=k.device)
    order = ((z >= 0) * bits).sum(-1).argsort(dim=-1, stable=True)
    if n > 128:

        def dist(x):
            pairs = take(x.float(), order).unflatten(-2, (128, 2))
            return (pairs[..., 0, :] - pairs[..., 1, :]).square().sum(-1)

        score = dist(z) * (
            1
            + dist(v)
            / v.float().square().sum(-1).mean(-1, keepdim=True).clamp_min(1e-10)
        )
        rank = (score.contiguous().view(torch.int32) & -128).argsort(
            dim=-1, stable=True
        )
        order = take(order.unflatten(-1, (128, 2)), rank).flatten(-2)

    def group(x):
        x = take(x.float(), order)
        if n <= 128:
            return x.unflatten(-2, (n, 256 // n)).mean(-2)
        p = 256 - n
        return torch.cat(
            [x[..., : 2 * p, :].unflatten(-2, (p, 2)).mean(-2), x[..., 2 * p :, :]], -2
        )

    return group(k), group(v)
