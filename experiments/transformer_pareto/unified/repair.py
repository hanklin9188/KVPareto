"""Fit the remaining down-projection residual on train activations only."""

import torch
from torch import nn
from torch.nn.functional import linear


class Repaired(nn.Module):
    def __init__(self, base, left, right):
        super().__init__()
        self.base = base
        self.register_buffer("left", left)
        self.register_buffer("right", right)

    def forward(self, x):
        return self.base(x) + linear(linear(x, self.left), self.right)


def repair(z, weight, layout, rank):
    keep, drop, dest, alpha = layout
    x = z[:, keep].float()
    residual = (z[:, drop].float() - x[:, dest] * alpha) @ weight[:, drop].float().T
    _, _, v = torch.pca_lowrank(residual, q=rank, center=False, niter=4)
    kernel = x @ x.T
    kernel.diagonal().add_(kernel.diagonal().mean().clamp_min(1e-8) * 0.01)
    a = x.T @ torch.linalg.solve(kernel, residual @ v)
    return a.T.contiguous().to(weight.dtype), v.contiguous().to(weight.dtype)
