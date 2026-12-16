"""Matrix-free SPD operator. Rows of basis are the columns of V."""
import math

import torch
from torch import nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _project(H, U, W, Basis, Z, D: tl.constexpr, R: tl.constexpr,
             BLOCK: tl.constexpr):
    i = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = (i // R) * D + col
    w = (i % R) * D + col
    h = tl.load(H + x, col < D, 0.).to(tl.float32)
    u = tl.load(U + x, col < D, 0.).to(tl.float32)
    weight = tl.load(W + w, col < D, 0.).to(tl.float32)
    v = tl.load(Basis + w, col < D, 0.).to(tl.float32)
    c = tl.sum(weight * h, 0)
    tl.store(Z + i, (c * c) * tl.sum(v * u, 0))


@triton.jit
def _expand(U, Basis, Z, Out, eps, D: tl.constexpr, R: tl.constexpr,
            RB: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(1)
    d = tl.program_id(0) * TILE + tl.arange(0, TILE)
    r = tl.arange(0, RB)
    z = tl.load(Z + row * R + r, r < R, 0.)
    v = tl.load(Basis + r[:, None] * D + d[None, :],
                (r[:, None] < R) & (d[None, :] < D), 0.).to(tl.float32)
    u = tl.load(U + row * D + d, d < D, 0.).to(tl.float32)
    tl.store(Out + row * D + d, tl.sum(v * z[:, None], 0) + eps * u, d < D)


class MetricHead(nn.Module):
    def __init__(self, dim=4096, rank=32, eps=1e-3):
        super().__init__()
        if not 1 <= rank <= dim or not math.isfinite(eps) or eps <= 0:
            raise ValueError("Require 1 <= rank <= dim and positive finite epsilon")
        self.eps = float(eps)
        self.coeff = nn.Linear(dim, rank, bias=False)
        self.basis = nn.Parameter(torch.empty(rank, dim))
        nn.init.orthogonal_(self.basis)

    def forward(self, h, u):
        z = self.coeff(h).square() * F.linear(u, self.basis)
        return torch.add(F.linear(z, self.basis.T), u, alpha=self.eps)

    @torch.inference_mode()
    def triton_forward(self, h, u, *, tiled=False):
        """Inference only, contiguous [batch, dim] tensors. FP32 reductions."""
        rank, dim = self.basis.shape
        if h.ndim != 2 or h.shape != u.shape or h.size(1) != dim or not h.size(0):
            raise ValueError("Expected matching nonempty [batch, dim] inputs")
        if dim > 8192 or rank > 128:
            raise ValueError("Kernel supports dim <= 8192 and rank <= 128")
        if not h.is_cuda or h.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError("Expected CUDA FP32, BF16 or FP16")
        for t in (h, u, self.basis, self.coeff.weight):
            if not t.is_contiguous() or t.device != h.device or t.dtype != h.dtype:
                raise ValueError("Expected contiguous tensors of matching device and dtype")
        with torch.cuda.device(h.device):
            batch = h.size(0)
            z = torch.empty((batch, rank), device=h.device, dtype=torch.float32)
            out = torch.empty_like(u)
            if tiled:
                if batch % 16 or rank != 32 or dim % 64 or h.dtype == torch.float32:
                    raise ValueError("Tiled path requires BF16/FP16, rank 32, 16-row and 64-column alignment")
                _batch_project[(batch // 16,)](
                    h, u, self.coeff.weight, self.basis, z, dim, rank, 16, num_warps=2)
                _batch_expand[(dim // 64, batch // 16)](
                    u, self.basis, z, out, self.eps, dim, rank, 16, num_warps=2)
                return out
            _project[(batch * rank,)](h, u, self.coeff.weight, self.basis, z,
                                     dim, rank, triton.next_power_of_2(dim), num_warps=4)
            _expand[(triton.cdiv(dim, 64), batch)](
                u, self.basis, z, out, self.eps, dim, rank,
                triton.next_power_of_2(rank), 64, num_warps=2)
            return out


@triton.jit
def _batch_project(H, U, W, Basis, Z, D: tl.constexpr, R: tl.constexpr,
                   B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.arange(0, R)
    c = tl.zeros((B, R), tl.float32)
    p = tl.zeros((B, R), tl.float32)
    for block in range(D // 64):
        d = block * 64 + tl.arange(0, 64)
        h = tl.load(H + i[:, None] * D + d[None, :])
        u = tl.load(U + i[:, None] * D + d[None, :])
        w = tl.load(W + j[:, None] * D + d[None, :])
        v = tl.load(Basis + j[:, None] * D + d[None, :])
        c = tl.dot(h, tl.trans(w), c)
        p = tl.dot(u, tl.trans(v), p)
    tl.store(Z + i[:, None] * R + j[None, :], c * c * p)


@triton.jit
def _batch_expand(U, Basis, Z, Out, eps, D: tl.constexpr, R: tl.constexpr,
                  B: tl.constexpr):
    i = tl.program_id(1) * B + tl.arange(0, B)
    j = tl.arange(0, R)
    d = tl.program_id(0) * 64 + tl.arange(0, 64)
    v = tl.load(Basis + j[:, None] * D + d[None, :])
    z = tl.load(Z + i[:, None] * R + j[None, :])
    offsets = i[:, None] * D + d[None, :]
    u = tl.load(U + offsets).to(tl.float32)
    tl.store(Out + offsets, tl.dot(z.to(v.dtype), v) + eps * u)
