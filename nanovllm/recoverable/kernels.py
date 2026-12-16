"""Full-width packed attention for fixed-address streaming CUDA Graphs."""

import torch
import triton as tr
import triton.language as tl


@tr.jit
def _load_codes(
    Codes,
    Scales,
    offset,
    t,
    r,
    valid,
    R: tl.constexpr,
    BITS: tl.constexpr,
    TOKEN: tl.constexpr = False,
):
    loc = offset + t[:, None] * R + r[None, :]
    if BITS == 16:
        return tl.load(Codes + loc, valid[:, None], 0.0)
    else:
        if TOKEN:
            scale = tl.load(Scales + offset // R + t)[:, None]
        else:
            scale = tl.load(Scales + (offset // (256 * R)) * R + r)[None, :]
        if BITS == 4:
            byte = tl.load(Codes + loc // 2, valid[:, None], 0).to(tl.int32)
            nibble = (byte >> (4 * (r[None, :] % 2))) & 15
            value = (nibble ^ 8) - 8
        else:
            value = tl.load(Codes + loc, valid[:, None], 0)
        return (value.to(tl.float32) * scale).to(tl.bfloat16)


@tr.jit
def _key_page(
    K,
    KeyCodes,
    KeyScales,
    Packed,
    seq,
    kv,
    page,
    valid,
    t,
    d,
    P: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    KB: tl.constexpr,
    E: tl.constexpr = 2,
):
    if KB == 16:
        key = tl.load(
            K + (((seq * P + page) * T + t[:, None]) * H + kv) * D + d[None, :],
            valid[:, None],
            0,
        )
    else:
        packed = tl.load(Packed + (seq * H + kv) * P + page)
        if packed == 0:
            phys = seq * E + tl.where(page == 0, 0, 1 + (page - 1) % (E - 1))
            key = tl.load(
                K + ((phys * T + t[:, None]) * H + kv) * D + d[None, :],
                valid[:, None],
                0,
            )
        else:
            ci = (seq * H + kv) * (P - E) + page - 1
            key = _load_codes(KeyCodes, KeyScales, ci * T * D, t, d, valid, D, KB)
    return key


@tr.jit
def _scaled_dot(x, codes, INT8: tl.constexpr):
    if INT8:
        scale = tl.maximum(tl.max(tl.abs(x), 1) / 127.0, 1.0e-20)
        quant = tl.floor(x / scale[:, None] + 0.5)
        quant = tl.minimum(127.0, tl.maximum(-127.0, quant)).to(tl.int8)
        return tl.dot(quant, codes, out_dtype=tl.int32).to(tl.float32) * scale[:, None]
    else:
        return tl.dot(x.to(tl.bfloat16), codes.to(tl.bfloat16))


@tr.jit
def _mma_base(
    KeyCodes,
    KeyScales,
    KB: tl.constexpr,
    Q,
    K,
    Payload,
    Offsets,
    Packed,
    Lengths,
    O,
    M,
    L,
    Codes,
    Scales,
    BITS: tl.constexpr,
    P: tl.constexpr,
    E: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    SCALE: tl.constexpr,
    MODE: tl.constexpr = 0,
    Slots=None,
    Skip: tl.constexpr = False,
    Linear: tl.constexpr = False,
    Direct: tl.constexpr = False,
):
    # One KV head and its query heads. Pad only the register tile for MMA.
    group, page = tl.program_id(0), tl.program_id(1)
    if Linear:
        group, page = page, group
    batch, kv = group // H, group % H
    i, d = tl.arange(0, 16), tl.arange(0, D)
    t = tl.arange(0, 256)
    row = group * G + i
    length = tl.load(Lengths + batch)
    if Skip:  # noqa: SIM102 - specialize before branching on a device scalar
        if length == 0:
            return
    valid = page * 256 + t < length
    if Slots is not None:
        batch = tl.load(Slots + batch)
        group = batch * H + kv
    q = tl.load(Q + row[:, None] * D + d[None, :], i[:, None] < G, 0)
    idx = group * P + page
    if Direct:
        tl.static_assert(KB == 8 and BITS == 8 and E == 2 and MODE == 0)
        if page * 256 >= length:
            dst = row * P + page
            tl.store(O + dst[:, None] * D + d[None, :], 0.0, i[:, None] < G)
            tl.store(M + dst, -1.0e30, i < G)
            tl.store(L + dst, 0.0, i < G)
            return
        packed = (page > 0) & ((page + 1) * 256 < length)
        off = tl.where(
            packed, group * (P - 2) + page - 1, group * E + (page > 0).to(tl.int32)
        ) * (256 * D)
    else:
        off, packed = tl.load(Offsets + idx), tl.load(Packed + idx)
    if Direct:
        if packed:
            ks = tl.load(KeyScales + off // 256 + d)
            kc = tl.load(KeyCodes + off + t[:, None] * D + d[None, :])
            k = (kc.to(tl.float32) * ks[None, :]).to(tl.bfloat16)
        else:
            phys = batch * E + (page > 0).to(tl.int32)
            k = tl.load(
                K + ((phys * 256 + t[:, None]) * H + kv) * D + d[None, :],
                valid[:, None],
                0,
            )
        scores = tl.dot(q, tl.trans(k)) * SCALE
    elif MODE != 0:
        tl.static_assert(KB == 8 and BITS == 8)
        if packed != 0:
            # Channel scales are shared by all 256 keys of the page.
            ks = tl.load(KeyScales + off // 256 + d)
            kc = tl.load(
                KeyCodes + off + t[:, None] * D + d[None, :], valid[:, None], 0
            )
            scores = (
                _scaled_dot(q.to(tl.float32) * ks[None, :], tl.trans(kc), MODE == 2)
                * SCALE
            )
        else:
            phys = batch * E + tl.where(page == 0, 0, 1 + (page - 1) % (E - 1))
            key = tl.load(
                K + ((phys * 256 + t[:, None]) * H + kv) * D + d[None, :],
                valid[:, None],
                0,
            )
            scores = tl.dot(q, tl.trans(key)) * SCALE
    else:
        k = _key_page(
            K,
            KeyCodes,
            KeyScales,
            Packed,
            batch,
            kv,
            page,
            valid,
            t,
            d,
            P,
            H,
            256,
            D,
            KB,
            E,
        )
        scores = tl.dot(q, tl.trans(k)) * SCALE
    scores = tl.where(valid[None, :], scores, -1.0e30)
    m = tl.max(scores, 1)
    w = tl.where(valid[None, :], tl.exp(scores - m[:, None]), 0.0)
    l = tl.sum(w, 1)
    inv = 1.0 / tl.maximum(l, 1.0e-20)
    if packed == 0:
        v = tl.load(Payload + off + t[:, None] * D + d[None, :], valid[:, None], 0)
        out = tl.dot(w.to(tl.bfloat16), v)
    else:
        if Direct:
            vs = tl.load(Scales + off // D + t)
            vc = tl.load(Codes + off + t[:, None] * D + d[None, :])
            v = (vc.to(tl.float32) * vs[:, None]).to(tl.bfloat16)
            out = tl.dot(w.to(tl.bfloat16), v)
        elif MODE != 0:
            # Keep the softmax denominator unscaled.
            vs = tl.load(Scales + off // D + t)
            vc = tl.load(Codes + off + t[:, None] * D + d[None, :], valid[:, None], 0)
            out = _scaled_dot(w * vs[None, :], vc, MODE == 2)
        else:
            v = _load_codes(Codes, Scales, off, t, d, valid, D, BITS, True)
            out = tl.dot(w.to(tl.bfloat16), v)
    dst = row * P + page
    tl.store(O + dst[:, None] * D + d[None, :], out * inv[:, None], i[:, None] < G)
    tl.store(M + dst, m, i < G)
    tl.store(L + dst, l, i < G)


class Reader:
    def __init__(self, cache, q, lengths):
        self.cache, self.q, self.lengths = cache, q, lengths
        self.rows = q.size(0) * q.size(1)
        self.h, self.d = cache.k.shape[-2:]
        self.group = q.size(1) // self.h
        self.o = torch.empty(
            self.rows, cache.pages, self.d, device=q.device, dtype=torch.float32
        )
        self.m = torch.empty_like(
            self.o[:, :, 0], memory_format=torch.contiguous_format
        )
        self.l = torch.empty_like(self.m)
        self.output = torch.empty_like(q, dtype=torch.float32)

    def run(self, slots=None, skip=False):
        rows = self.q.size(0) * self.q.size(1)
        c = self.cache
        linear = getattr(self, "linear", False)
        grid = (rows // self.group, c.pages)
        _mma_base[grid[::-1] if linear else grid](
            c.key_codes,
            c.key_scales,
            c.key_bits,
            self.q,
            c.k,
            c.payload,
            c.offsets,
            c.packed,
            self.lengths,
            self.o,
            self.m,
            self.l,
            c.codes,
            c.scales,
            c.bits,
            c.pages,
            c.edges,
            self.h,
            self.d,
            self.group,
            self.d**-0.5,
            getattr(self, "compute_mode", 0),
            slots,
            skip,
            linear,
            getattr(self, "direct", False),
            num_warps=getattr(self, "warps", 8),
        )
        _finish[(rows,)](
            self.o,
            self.m,
            self.l,
            self.output,
            c.pages,
            self.d,
            tr.next_power_of_2(c.pages),
            self.lengths if skip else None,
            self.h * self.group,
            num_warps=8,
        )
        return self.output[: len(self.q)]

    def workspace_bytes(self):
        return sum(x.nbytes for x in (self.o, self.m, self.l, self.output))


@tr.jit
def _finish(
    O,
    M,
    L,
    Output,
    PAGES: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    Lengths=None,
    Heads: tl.constexpr = 16,
):
    row = tl.program_id(0)
    if Lengths is not None:  # noqa: SIM102 - omit the load for the legacy reader
        if tl.load(Lengths + row // Heads) == 0:
            # An inactive row has no partials. Never reduce stale workspace.
            tl.store(Output + row * D + tl.arange(0, D), 0.0)
            return
    p, d = tl.arange(0, BLOCK), tl.arange(0, D)
    idx = row * PAGES + p
    m = tl.load(M + idx, p < PAGES, -1.0e30)
    l = tl.load(L + idx, p < PAGES, 0.0)
    u = l * tl.exp(m - tl.max(m, 0))
    mass = u / tl.maximum(tl.sum(u, 0), 1.0e-20)
    values = tl.load(O + idx[:, None] * D + d[None, :], p[:, None] < PAGES, 0.0)
    tl.store(Output + row * D + d, tl.sum(mass[:, None] * values, 0))
