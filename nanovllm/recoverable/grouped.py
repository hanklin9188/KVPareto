"""Grouped QC7 pages with BF16 first page and rotating tail."""

import torch
import triton as tr
import triton.language as tl

from nanovllm.recoverable.kernels import _finish
from nanovllm.recoverable.stream import StreamWindow


@tr.jit
def _ring(page, E: tl.constexpr):
    # Keep physical page zero fixed. Final 8K pages retain the calibrated layout.
    return tl.where(page == 0, 0, 1 + (page + 32 * (E - 1) - (32 - E) - 1) % (E - 1))


@tr.jit
def _append(
    K,
    V,
    EdgeK,
    EdgeV,
    Lengths,
    KS: tl.constexpr,
    VS: tl.constexpr,
    E: tl.constexpr,
    Slots=None,
):
    b = tl.program_id(0)
    pos = tl.load(Lengths + b) - 1
    if pos < 0:
        return
    i = tl.arange(0, 1024)
    slot = b if Slots is None else tl.load(Slots + b)
    offset = (
        ((slot * 8 + i // 128) * E + _ring(pos // 256, E)) * 256 + pos % 256
    ) * 128 + i % 128
    tl.store(EdgeK + offset, tl.load(K + b * KS + i))
    tl.store(EdgeV + offset, tl.load(V + b * VS + i))


@tr.jit
def _attention(
    Q,
    K,
    KS,
    V,
    VS,
    EdgeK,
    EdgeV,
    Lengths,
    O,
    M,
    L,
    N: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    KB: tl.constexpr,
    VB: tl.constexpr,
    TILES: tl.constexpr,
    Slots=None,
    Skip: tl.constexpr = False,
    G: tl.constexpr = 2,
):
    group, tile = tl.program_id(0), tl.program_id(1)
    row = group * G + tl.arange(0, 16)
    active = tl.arange(0, 16) < G
    d = tl.arange(0, 128)
    t = tl.arange(0, 256)
    length = tl.load(Lengths + group // 8)
    if Skip:  # noqa: SIM102 - specialize before branching on a device scalar
        if length == 0:
            return
    if Slots is not None:
        group = tl.load(Slots + group // 8) * 8 + group % 8
    q = tl.load(Q + row[:, None] * 128 + d[None, :], active[:, None], 0)
    history = tl.maximum(0, (length + 255) // 256 - E)
    if tile < TILES - E:
        i = tile * 256 + t
        valid = i < history * N
        token = group * H * N + i
        loc = token[:, None] * 128 + d[None, :]
        if KB == 16:
            k = tl.load(K + loc, valid[:, None], 0.0)
        else:
            if KB == 4:
                byte = tl.load(K + loc // 2, valid[:, None], 0).to(tl.int32)
                key = (((byte >> (4 * (d[None, :] % 2))) & 15) ^ 8) - 8
            else:
                key = tl.load(K + loc, valid[:, None], 0)
            scale = tl.load(
                KS + (group * H + i[:, None] // N) * 128 + d[None, :],
                valid[:, None],
                0.0,
            )
            k = (key.to(tl.float32) * scale).to(tl.bfloat16)
        if N <= 128:
            bias = tl.full(
                (256,),
                0.6931471805599453 * (1 if N == 128 else (2 if N == 64 else 3)),
                tl.float32,
            )
        else:
            bias = tl.where(i % N < 256 - N, 0.6931471805599453, 0.0)
    else:
        edge = tile - (TILES - E)
        page = tl.where(edge == 0, 0, history + edge)
        edge = _ring(page, E)
        valid = page * 256 + t < length
        loc = ((group * E + edge) * 256 + t[:, None]) * 128 + d[None, :]
        k = tl.load(EdgeK + loc, valid[:, None], 0.0)
        bias = tl.full((256,), 0.0, tl.float32)
    scores = tl.dot(q, tl.trans(k)) * 0.08838834764831845 + bias[None, :]
    scores = tl.where(valid[None, :], scores, -1.0e30)
    maximum = tl.max(scores, 1)
    weights = tl.where(valid[None, :], tl.exp(scores - maximum[:, None]), 0.0)
    mass = tl.sum(weights, 1)
    if tile < TILES - E:
        token = group * H * N + tile * 256 + t
        if VB == 16:
            v = tl.load(V + loc, valid[:, None], 0.0)
        else:
            if VB == 4:
                code = tl.load(V + loc // 2, valid[:, None], 0).to(tl.int32)
                code = (((code >> (4 * (d[None, :] % 2))) & 15) ^ 8) - 8
            else:
                code = tl.load(V + loc, valid[:, None], 0).to(tl.int32)
            vs = tl.load(VS + token, valid, 0.0)
            v = (code.to(tl.float32) * vs[:, None]).to(tl.bfloat16)
    else:
        v = tl.load(EdgeV + loc, valid[:, None], 0.0)
    out = tl.dot(weights.to(tl.bfloat16), v)
    dst = row * TILES + tile
    tl.store(M + dst, maximum, active)
    tl.store(L + dst, mass, active)
    tl.store(
        O + dst[:, None] * 128 + d[None, :],
        out / tl.maximum(mass[:, None], 1.0e-20),
        active[:, None],
    )


class GroupedBase(StreamWindow):
    def __init__(self, slots, layout, g, *, group=2):
        if group not in (2, 3):
            raise ValueError("Unsupported query group size")
        self.group = group
        self.heads = 8 * group
        n, kb, vb, delay = layout
        if n not in (32, 64, 128, 192, 224) or (kb, vb) not in (
            (16, 16),
            (8, 8),
            (8, 4),
            (4, 8),
            (4, 4),
        ):
            raise ValueError(layout)
        self.slots, self.g, self.kb = slots, g, kb
        b = len(slots)
        e = 2 + delay
        h = 32 - e
        self.h, self.e, self.n, self.vb = h, e, n, vb
        self.tiles = e + tr.cdiv(h * n, 256)

        def alloc(*shape, dtype=torch.float32):
            return torch.zeros(*shape, dtype=dtype, device=slots.device)

        self.k = alloc(
            b,
            8,
            h,
            n,
            min(128, 16 * kb),
            dtype=torch.bfloat16 if kb == 16 else torch.int8,
        )
        self.ks = alloc(b, 8, h, 128) if kb != 16 else None
        self.v = alloc(
            b,
            8,
            h,
            n,
            min(128, 16 * vb),
            dtype=torch.bfloat16 if vb == 16 else torch.int8,
        )
        self.vs = alloc(b, 8, h, n) if vb != 16 else None
        self.edges = [alloc(b, 8, e, 256, 128, dtype=torch.bfloat16) for _ in range(2)]
        self.o = alloc(b * self.heads, self.tiles, 128)
        self.m = alloc(b * self.heads, self.tiles)
        self.l = alloc(b * self.heads, self.tiles)
        self.out = alloc(b, self.heads, 128)

    @property
    def reader(self):
        return self

    @property
    def cache(self):
        return self

    def memory(self):
        return {
            "persistent_cache_bytes": sum(
                t.nbytes
                for t in (self.k, self.ks, self.v, self.vs, *self.edges)
                if t is not None
            )
        }

    def workspace_bytes(self):
        return sum(t.nbytes for t in (self.o, self.m, self.l, self.out))

    def decode(self, q, k, v, lengths):
        b = len(q)
        slots = getattr(self, "decode_slots", None)
        skip = getattr(self, "skip_empty", False)
        if getattr(self, "rolling", False):
            self.seal(k, v, None, lengths)
        _append[(b,)](
            k, v, *self.edges, lengths, k.stride(0), v.stride(0), self.e, slots
        )
        _attention[(b * 8, self.tiles)](
            q.contiguous(),
            self.k,
            self.ks,
            self.v,
            self.vs,
            *self.edges,
            lengths,
            self.o,
            self.m,
            self.l,
            self.n,
            self.h,
            self.e,
            self.kb,
            self.vb,
            self.tiles,
            slots,
            skip,
            self.group,
            num_warps=8,
        )
        _finish[(b * self.heads,)](
            self.o,
            self.m,
            self.l,
            self.out,
            self.tiles,
            128,
            tr.next_power_of_2(self.tiles),
            lengths if skip else None,
            self.heads,
            num_warps=8,
        )
        return self.out[:b].to(q.dtype)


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
    Cu,
    Lengths,
    SK: tl.constexpr,
    SV: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    KB: tl.constexpr,
    VB: tl.constexpr,
    T: tl.constexpr,
):
    page, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    E: tl.constexpr = 32 - H
    if Cu is not None:
        slot = tl.load(Slots + batch)
        begin = tl.load(Cu + batch)
        length = tl.load(Cu + batch + 1) - begin
        if page * 256 >= length:
            return
    else:
        slot = batch if Slots is None else tl.load(Slots + batch)
        pos = tl.load(Lengths + batch) - 1
        if (pos < E * 256) | (pos % 256 != 0):
            return
        page = pos // 256 - (E - 1)
        length = pos + 1
        begin = 0
    i = tl.arange(0, 256)
    d = tl.arange(0, 128)
    start = begin + page * 256
    kp = K + start * SK + head * 128
    vp = V + start * SV + head * 128
    if Cu is None:
        offset = ((slot * 8 + head) * E + _ring(page, E)) * 32768
        kp = K + offset
        vp = V + offset
    if (page == 0) | ((page + E - 1) * 256 >= length):
        edge = _ring(page, E)
        loc = (
            ((slot * 8 + head) * (32 - H) + edge) * 32768
            + i[:, None] * 128
            + d[None, :]
        )
        valid = (page * 256 + i) < length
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


class FusedWindow(GroupedBase):
    def __init__(self, slots, layout, g, *, group=2):
        super().__init__(
            slots,
            layout,
            {
                "query_hash": g["query_hash"]
                .to(device=slots.device, dtype=torch.bfloat16)
                .contiguous()
            },
            group=group,
        )

    def seal(self, k, v, cu, lengths):
        if cu is None:
            grid = (1, 8, len(lengths))
            k, v = self.edges
            slots = getattr(self, "decode_slots", None)
            sk = sv = 128
        else:
            grid = (32, 8, len(cu) - 1)
            slots = self.slots
            sk, sv = k.stride(0), v.stride(0)
        _seal[grid](
            k,
            v,
            self.g["query_hash"],
            slots,
            *self.edges,
            self.k,
            self.ks,
            self.v,
            self.vs,
            cu,
            lengths,
            sk,
            sv,
            self.n,
            self.h,
            self.kb,
            self.vb,
            tr.next_power_of_2(self.n),
            num_warps=8,
        )
