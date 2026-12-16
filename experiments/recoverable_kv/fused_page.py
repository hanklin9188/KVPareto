"""One CTA per prefill page and KV head, reading original post-RoPE views."""

import torch
import triton as tr
import triton.language as tl

from selective_kernel import GroupedWindow


@tr.jit
def _store(
    z,
    Codes,
    Scales,
    block,
    N: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    VALUE: tl.constexpr,
):
    i = tl.arange(0, T)
    d = tl.arange(0, 128)
    row = block * N + i
    if B == 16:
        tl.store(Codes + row[:, None] * 128 + d[None, :], z, i[:, None] < N)
    else:
        limit: tl.constexpr = (1 << (B - 1)) - 1
        if VALUE:
            scale = tl.maximum(tl.max(tl.abs(z), 1) / limit, 1.0e-12)
            tl.store(Scales + row, scale, i < N)
            x = tl.div_rn(z, scale[:, None])
        else:
            peak = tl.max(tl.where(i[:, None] < N, tl.abs(z), 0.0), 0)
            scale = tl.maximum(peak / limit, 1.0e-12)
            tl.store(Scales + block * 128 + d, scale)
            x = tl.div_rn(z, scale[None, :])
        q = tl.maximum(-limit, tl.minimum(limit, tl.floor(x + 0.5))).to(tl.int32)
        if B == 8:
            tl.store(Codes + row[:, None] * 128 + d[None, :], q, i[:, None] < N)
        else:
            lo, hi = tl.split(tl.reshape(q, (T, 64, 2)))
            tl.store(
                Codes + row[:, None] * 64 + tl.arange(0, 64)[None, :],
                (lo & 15) | (hi << 4),
                i[:, None] < N,
            )


@tr.jit
def _means(X, stride: tl.constexpr, order, N: tl.constexpr):
    d = tl.arange(0, 128)
    if N <= 128:
        x = tl.load(X + order[:, None] * stride + d[None, :])
        return tl.sum(tl.reshape(x.to(tl.float32), (N, 256 // N, 128)), 1) * (N / 256.0)
    else:
        i = tl.arange(0, 256)
        pairs: tl.constexpr = 256 - N
        pos = tl.minimum(255, tl.where(i < pairs, 2 * i, i + pairs))
        first = tl.gather(order, pos, axis=0)
        second = tl.gather(order, tl.minimum(pos + 1, 255), axis=0)
        a = tl.load(X + first[:, None] * stride + d[None, :]).to(tl.float32)
        b = tl.load(
            X + second[:, None] * stride + d[None, :], i[:, None] < pairs, 0.0
        ).to(tl.float32)
        return tl.where(i[:, None] < pairs, (a + b) * 0.5, a)


@tr.jit
def _rank_pairs(order, projected, V, VS: tl.constexpr):
    # A 16-dimensional query sketch replaces the full covariance calculation.
    # Pick the lowest-cost adjacent pairs. Tie break on sorted pair position.
    d = tl.arange(0, 128)
    z = tl.gather(projected, tl.broadcast_to(order[:, None], (256, 16)), axis=0)
    a, b = tl.split(tl.permute(tl.reshape(z, (128, 2, 16)), (0, 2, 1)))
    dk = tl.sum((a - b) * (a - b), 1)
    v = tl.load(V + order[:, None] * VS + d[None, :]).to(tl.float32)
    x, y = tl.split(tl.permute(tl.reshape(v, (128, 2, 128)), (0, 2, 1)))
    dv = tl.sum((x - y) * (x - y), 1)
    norm = tl.maximum(tl.sum(tl.sum(v * v, 1), 0) / 256.0, 1.0e-10)
    score = dk * (1.0 + dv / norm)
    p = tl.arange(0, 128)
    code = (score.to(tl.int32, bitcast=True) & -128) | p
    ranked = tl.sort(code) & 127
    a0, b0 = tl.split(tl.reshape(order, (128, 2)))
    return tl.reshape(
        tl.join(tl.gather(a0, ranked, axis=0), tl.gather(b0, ranked, axis=0)), (256,)
    )


@tr.jit
def _seal(
    K,
    V,
    Hash,
    Slots,
    EdgesK,
    EdgesV,
    KC,
    KS,
    VC,
    VS,
    Length,
    SK: tl.constexpr,
    SV: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    KB: tl.constexpr,
    VB: tl.constexpr,
    T: tl.constexpr,
):
    page, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(Slots + batch)
    i = tl.arange(0, 256)
    d = tl.arange(0, 128)
    start = batch * Length + page * 256
    kp = K + start * SK + head * 128
    vp = V + start * SV + head * 128
    if (page == 0) | (page > H):
        edge = tl.where(page == 0, 0, page - H)
        loc = (
            ((slot * 8 + head) * (32 - H) + edge) * 32768
            + i[:, None] * 128
            + d[None, :]
        )
        valid = (page * 256 + i) < Length
        tl.store(
            EdgesK + loc,
            tl.load(kp + i[:, None] * SK + d[None, :], valid[:, None], 0.0),
        )
        tl.store(
            EdgesV + loc,
            tl.load(vp + i[:, None] * SV + d[None, :], valid[:, None], 0.0),
        )
    else:
        j = tl.arange(0, 16)
        k = tl.load(kp + i[:, None] * SK + d[None, :])
        r = tl.load(Hash + head * 2048 + d[:, None] * 16 + j[None, :])
        z = tl.dot(k, r)
        code = tl.sum(tl.where(z >= 0, 1 << (15 - j[None, :]), 0), 1)
        order = tl.sort((code << 8) | i) & 255
        if N > 128:
            order = _rank_pairs(order, z, vp, SV)
        block = (slot * 8 + head) * H + page - 1
        _store(_means(kp, SK, order, N), KC, KS, block, N, KB, T, False)
        _store(_means(vp, SV, order, N), VC, VS, block, N, VB, T, True)


class FusedWindow(GroupedWindow):
    def __init__(self, slots, layout, g):
        super().__init__(
            slots,
            layout,
            {
                "query_hash": g["query_hash"]
                .to(device=slots.device, dtype=torch.bfloat16)
                .contiguous()
            },
        )

    def seal(self, k, v, cu, lengths):
        b = len(cu) - 1 if cu is not None else 0
        if not 0 < b <= len(self.slots) or len(k) not in (8064 * b, 8065 * b):
            raise ValueError("Expected fixed 8K benchmark prefill")
        _seal[(32, 8, b)](
            k,
            v,
            self.g["query_hash"],
            self.slots,
            *self.edges,
            self.k,
            self.ks,
            self.v,
            self.vs,
            len(k) // b,
            k.stride(0),
            v.stride(0),
            self.n,
            self.h,
            self.kb,
            self.vb,
            tr.next_power_of_2(self.n),
            num_warps=8,
        )
