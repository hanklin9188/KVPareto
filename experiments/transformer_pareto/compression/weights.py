"""Symmetric group-128 weight-only packing with fused BF16 Triton matmul."""

import torch
import triton
import triton.language as tl
from nanovllm.utils.context import get_context
from torch import nn


def pack(w, bits):
    assert bits in (4, 8) and w.shape[1] % 128 == 0
    groups = w.float().reshape(w.shape[0], -1, 128)
    limit = (1 << (bits - 1)) - 1
    scale = (groups.abs().amax(-1).clamp_min(1e-8) / limit).to(w.dtype)
    q = (
        (groups / scale[..., None])
        .round()
        .clamp(-limit, limit)
        .to(torch.int8)
        .view_as(w)
    )
    if bits == 4:
        q = ((q[:, ::2] & 15) | ((q[:, 1::2] & 15) << 4)).to(torch.uint8)
    return q.contiguous(), scale


def unpack(q, s, bits):
    if bits == 4:
        q = torch.stack((q & 15, q >> 4), -1).flatten(-2).to(torch.int8)
        q = (q ^ 8) - 8
    return (q.unflatten(-1, (-1, 128)) * s.unsqueeze(-1)).flatten(-2)


@triton.jit
def _gemm(
    X,
    W,
    S,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    BM: tl.constexpr,
):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * 64 + tl.arange(0, 64)
    acc = tl.zeros((BM, 64), tl.float32)
    for t in range(K // 128):
        k = t * 128 + tl.arange(0, 128)
        x = tl.load(X + i[:, None] * K + k[None, :], i[:, None] < M, 0.0)
        if B == 4:
            raw = tl.load(W + j[:, None] * (K // 2) + k[None, :] // 2).to(tl.int32)
            q = (((raw >> ((k[None, :] % 2) * 4)) & 15) ^ 8) - 8
        else:
            q = tl.load(W + j[:, None] * K + k[None, :])
        scale = tl.load(S + j * (K // 128) + t)
        w = (q.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
        acc += tl.dot(x, tl.trans(w))
    tl.store(Y + i[:, None] * N + j[None, :], acc, i[:, None] < M)


class Packed(nn.Module):
    def __init__(self, w, bits, head=False):
        super().__init__()
        self.bits = bits
        self.head = head
        self.n, self.k = w.shape
        assert self.n % 64 == 0 and w.dtype == torch.bfloat16
        parts = [pack(chunk, bits) for chunk in w.split(4096)]
        self.register_buffer("q", torch.cat([v[0] for v in parts]))
        self.register_buffer("scale", torch.cat([v[1] for v in parts]))

    def forward(self, x):
        if self.head and get_context().is_prefill:
            x = x[get_context().cu_seqlens_q[1:] - 1]
        x = x.contiguous()
        m, k = x.shape
        assert k == self.k and x.dtype == torch.bfloat16
        y = x.new_empty((m, self.n))
        bm = 16 if m <= 16 else 64
        _gemm[(triton.cdiv(m, bm), self.n // 64)](
            x, self.q, self.scale, y, m, self.n, k, self.bits, bm
        )
        return y


class Lookup(nn.Module):
    def __init__(self, packed):
        super().__init__()
        self.packed = packed

    def forward(self, x):
        p = self.packed
        return unpack(p.q[x], p.scale[x], p.bits)


def convert(model, plan, counts, selected=None):
    for i, l in enumerate(model.model.layers):
        for key, module, attrs in [
            ("mlp", l.mlp, ["gate_up_proj", "down_proj"]),
            ("attention", l.self_attn, ["qkv_proj", "o_proj"]),
        ]:
            if key == "mlp" and selected is not None and not selected[i]:
                continue
            if key in plan and (not plan.get("selective") or counts[i]):
                for attr in attrs:
                    linear = getattr(module, attr)
                    assert linear.bias is None
                    setattr(module, attr, Packed(linear.weight, plan[key]))
    if "head" in plan:
        assert (
            model.lm_head.weight.data_ptr()
            == model.model.embed_tokens.weight.data_ptr()
        )
        model.lm_head = Packed(model.lm_head.weight, plan["head"], True)
        model.model.embed_tokens = Lookup(model.lm_head)
