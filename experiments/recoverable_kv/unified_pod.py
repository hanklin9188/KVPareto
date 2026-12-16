"""One grid dispatches QC7 decode pages and BF16 causal prompt tiles."""

import torch
import triton as tr
import triton.language as tl
from nanovllm.recoverable.kernels import _mma_base

from interleave import P


@tr.jit
def _joint(
    Q,
    K,
    V,
    Y,
    N: tl.constexpr,
    End,
    KC,
    KS,
    KB: tl.constexpr,
    DQ,
    DK,
    DV,
    Offsets,
    Packed,
    Lengths,
    O,
    M,
    L,
    Codes,
    Scales,
    Bits: tl.constexpr,
    Pages: tl.constexpr,
    Edges: tl.constexpr,
    Mode: tl.constexpr,
    Groups: tl.constexpr,
):
    g = tl.program_id(0)
    if g < Groups:
        _mma_base(
            KC,
            KS,
            KB,
            DQ,
            DK,
            DV,
            Offsets,
            Packed,
            Lengths,
            O,
            M,
            L,
            Codes,
            Scales,
            Bits,
            Pages,
            Edges,
            8,
            128,
            2,
            128**-0.5,
            Mode,
        )
    else:
        task = (g - Groups) * Pages + tl.program_id(1)
        b = task // 16
        head = task % 16
        if b * 64 < N:
            x = b * 64 + tl.arange(0, 64)
            d = tl.arange(0, 128)
            off = (x[:, None] * 16 + head) * 128 + d[None, :]
            q = tl.load(Q + off, x[:, None] < N, 0.0)
            m = tl.full((64,), -float("inf"), tl.float32)
            l = tl.zeros((64,), tl.float32)
            acc = tl.zeros((64, 128), tl.float32)
            for j in range(0, End - N + (b + 1) * 64, 64):
                y = j + tl.arange(0, 64)
                pos = (y[:, None] * 8 + head // 2) * 128 + d[None, :]
                k = tl.load(K + pos, y[:, None] < End, 0.0)
                v = tl.load(V + pos, y[:, None] < End, 0.0)
                s = tl.dot(q, tl.trans(k)) * (128**-0.5)
                s = tl.where(
                    (y[None, :] < End) & (y[None, :] <= End - N + x[:, None]),
                    s,
                    -float("inf"),
                )
                nm = tl.maximum(m, tl.max(s, 1))
                p = tl.exp(s - nm[:, None])
                alpha = tl.exp(m - nm)
                l = l * alpha + tl.sum(p, 1)
                acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
                m = nm
            tl.store(Y + off, acc / l[:, None], x[:, None] < N)


def joint(q, k, v, r):
    c = r.cache
    groups = r.rows // r.group
    assert (r.group, r.h, r.d) == (2, 8, 128)
    out = torch.empty_like(q.contiguous())
    _joint[(groups + tr.cdiv(tr.cdiv(len(q), 64) * 16, c.pages), c.pages)](
        q.contiguous(),
        k,
        v,
        out,
        len(q),
        len(k),
        c.key_codes,
        c.key_scales,
        c.key_bits,
        r.q,
        c.k,
        c.payload,
        c.offsets,
        c.packed,
        r.lengths,
        r.o,
        r.m,
        r.l,
        c.codes,
        c.scales,
        c.bits,
        c.pages,
        c.edges,
        getattr(r, "compute_mode", 0),
        groups,
        num_warps=8,
    )
    return out, r.finish().to(q.dtype)


def attention(u, i, w, q, k, v):
    stage = u.stages[i]
    n, end = u.n, u.ctx.max_seqlen_k
    assert stage.end + n == end <= P
    stage.k[stage.end : end].copy_(k[:n])
    stage.v[stage.end : end].copy_(v[:n])
    if end == P:
        w.seal(stage.k, stage.v, u.ctx.cu_seqlens_k, None)
    stage.end = 0 if end == P else end
    r = w.prepare_decode(q[n:], k[n:], v[n:], u.g["context_lens"])
    return torch.cat(joint(q[:n], stage.k[:end], stage.v[:end], r))
