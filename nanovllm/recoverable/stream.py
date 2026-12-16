"""Stable per-request arenas with BF16 edges and a rolling, sealable tail."""

import torch
import triton
import triton.language as tl

from nanovllm.utils.context import get_context

from .kernels import Reader
from .packing import PackedCache


@triton.jit
def _pack(
    z,
    Codes,
    Scales,
    ci,
    t,
    r,
    R: tl.constexpr,
    BITS: tl.constexpr,
    TOKEN: tl.constexpr = False,
):
    off = ci * 256 * R
    if BITS == 16:
        tl.store(Codes + off + t[:, None] * R + r[None, :], z)
    else:
        limit: tl.constexpr = (1 << (BITS - 1)) - 1
        if TOKEN:
            scale = tl.maximum(
                tl.max(tl.abs(z.to(tl.float32)), 1) * (1.0 / limit), 1.0e-12
            )
            tl.store(Scales + ci * 256 + t, scale)
            broadcast = scale[:, None]
        else:
            scale = tl.maximum(
                tl.max(tl.abs(z.to(tl.float32)), 0) * (1.0 / limit), 1.0e-12
            )
            tl.store(Scales + ci * R + r, scale)
            broadcast = scale[None, :]
        a = tl.div_rn(z.to(tl.float32), broadcast)
        q = tl.maximum(-limit, tl.minimum(limit, tl.floor(a + 0.5))).to(tl.int32)
        if BITS == 8:
            tl.store(Codes + off + t[:, None] * R + r[None, :], q)
        else:
            lo, hi = tl.split(tl.reshape(q, (256, R // 2, 2)))
            j = tl.arange(0, R // 2)
            tl.store(
                Codes + off // 2 + t[:, None] * (R // 2) + j[None, :],
                (lo & 15) | ((hi & 15) << 4),
            )


@triton.jit
def _seal(
    KeyCodes,
    KeyScales,
    KB: tl.constexpr,
    K,
    V,
    Cu,
    Slots,
    Lengths,
    Keys,
    Edges,
    Codes,
    Scales,
    Offsets,
    Packed,
    KS: tl.constexpr,
    VS: tl.constexpr,
    P: tl.constexpr,
    E: tl.constexpr,
    BITS: tl.constexpr,
):
    # Prefill loads from packed QKV. On rollover load only the previous tail.
    b, h = tl.program_id(0), tl.program_id(1)
    t, d = tl.arange(0, 256), tl.arange(0, 128)
    if Cu is not None:
        slot = tl.load(Slots + b)
        page = tl.program_id(2)
        begin = tl.load(Cu + b)
        length = tl.load(Cu + b + 1) - begin
        if page * 256 >= length:
            return
        token = page * 256 + t
        valid = token < length
        k = tl.load(
            K + (begin + token[:, None]) * KS + h * 128 + d[None, :], valid[:, None], 0
        )
        edge_page = (page == 0) | ((page + E - 1) * 256 >= length)
        if KB == 16:
            tl.store(
                Keys + ((slot * P * 256 + token[:, None]) * 8 + h) * 128 + d[None, :],
                k,
                valid[:, None],
            )
        else:
            if edge_page:
                edge_token = (
                    slot * E + tl.where(page == 0, 0, 1 + (page - 1) % (E - 1))
                ) * 256 + t
                tl.store(Keys + (edge_token[:, None] * 8 + h) * 128 + d[None, :], k)
        v = tl.load(
            V + (begin + token[:, None]) * VS + h * 128 + d[None, :], valid[:, None], 0
        )
        if (page == 0) | ((page + E - 1) * 256 >= length):
            edge = (
                (slot * 8 + h) * E + tl.where(page == 0, 0, 1 + (page - 1) % (E - 1))
            ) * 32768
            tl.store(Edges + edge + t[:, None] * 128 + d[None, :], v)
            idx = (slot * 8 + h) * P + page
            tl.store(Packed + idx, 0)
            tl.store(Offsets + idx, edge)
            return
    else:
        slot = b
        pos = tl.load(Lengths + b) - 1
        if (pos < E * 256) | (pos % 256 != 0):
            return
        page = pos // 256 - (E - 1)
        ring = 1 + (page - 1) % (E - 1)
        if KB != 16:
            k = tl.load(
                Keys
                + (((slot * E + ring) * 256 + t[:, None]) * 8 + h) * 128
                + d[None, :]
            )
        v = tl.load(
            Edges + ((slot * 8 + h) * E + ring) * 32768 + t[:, None] * 128 + d[None, :]
        )
    idx = (slot * 8 + h) * P + page
    ci = (slot * 8 + h) * (P - E) + page - 1
    if KB != 16:
        _pack(k, KeyCodes, KeyScales, ci, t, d, 128, KB)
    _pack(v, Codes, Scales, ci, t, d, 128, BITS, True)
    tl.store(Offsets + idx, ci * 32768)
    tl.store(Packed + idx, 1)


@triton.jit
def _write(
    KB: tl.constexpr,
    K,
    V,
    Keys,
    Edges,
    Offsets,
    Packed,
    Lengths,
    KS: tl.constexpr,
    VS: tl.constexpr,
    P: tl.constexpr,
    E: tl.constexpr,
):
    b = tl.program_id(0)
    pos = tl.load(Lengths + b) - 1
    if pos < 0:
        return
    page = pos // 256
    x = tl.arange(0, 1024)
    if KB == 16:
        physical = b * P * 256 + pos
    else:
        physical = (
            b * E + tl.where(page == 0, 0, 1 + (page - 1) % (E - 1))
        ) * 256 + pos % 256
    tl.store(Keys + physical * 1024 + x, tl.load(K + b * KS + x))
    edge = (
        (b * 8 + x // 128) * E + tl.where(page == 0, 0, 1 + (page - 1) % (E - 1))
    ) * 32768
    tl.store(Edges + edge + pos % 256 * 128 + x % 128, tl.load(V + b * VS + x))
    if pos % 256 == 0:
        ring = tl.where(page == 0, 0, 1 + (page - 1) % (E - 1))
        h = tl.arange(0, 8)
        tl.store(Offsets + (b * 8 + h) * P + page, ((b * 8 + h) * E + ring) * 32768)
        tl.store(Packed + (b * 8 + h) * P + page, 0)


class StreamWindow:
    def __init__(self, cfg, slots, key_bits, value_bits, delay_pages=0):
        b, p = cfg.max_num_seqs, cfg.max_model_len // 256
        edges = 2 + delay_pages
        if not 2 <= edges < p:
            raise ValueError("Unsupported history window")
        bits = value_bits
        self.slots = slots

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(shape, device="cuda", dtype=dtype)

        bf = torch.bfloat16
        c = PackedCache(
            zeros(b, p if key_bits == 16 else edges, 256, 8, 128, dtype=bf),
            zeros(b, 8, edges, 256, 128, dtype=bf),
            zeros(b, 8, p, dtype=torch.int64),
            zeros(b, 8, p, dtype=torch.int32),
            pages=p,
            edges=edges,
            key_bits=key_bits,
            bits=bits,
        )
        if key_bits != 16:
            c.key_codes = zeros(
                b,
                8,
                p - edges,
                256,
                128 if key_bits == 8 else 64,
                dtype={8: torch.int8, 4: torch.uint8}[key_bits],
            )
            c.key_scales = zeros(b, 8, p - edges, 128)
        c.codes = zeros(
            b,
            8,
            p - edges,
            256,
            64 if bits == 4 else 128,
            dtype={16: bf, 8: torch.int8, 4: torch.uint8}[bits],
        )
        c.scales = zeros(b, 8, p - edges, 256) if bits < 16 else None
        self.reader = Reader(
            c,
            zeros(b, 16, 128, dtype=bf),
            torch.full((b,), p * 256, device="cuda", dtype=torch.int32),
        )

    def seal(self, k, v, cu, lengths):
        reader = self.reader
        c = reader.cache
        grid = (cu.numel() - 1, 8, c.pages) if cu is not None else (len(lengths), 8, 1)
        _seal[grid](
            c.key_codes,
            c.key_scales,
            c.key_bits,
            k,
            v,
            cu,
            self.slots,
            lengths,
            c.k,
            c.payload,
            c.codes,
            c.scales,
            c.offsets,
            c.packed,
            k.stride(0),
            v.stride(0),
            c.pages,
            c.edges,
            c.bits,
            num_warps=8,
        )

    def prefill(self, k, v):
        self.seal(k, v, get_context().cu_seqlens_q, None)

    def decode(self, q, k, v, lengths):
        r = self.reader
        c = r.cache
        self.seal(k, v, None, lengths)
        _write[(len(q),)](
            c.key_bits,
            k,
            v,
            c.k,
            c.payload,
            c.offsets,
            c.packed,
            lengths,
            k.stride(0),
            v.stride(0),
            c.pages,
            c.edges,
        )
        r.q = q.contiguous()
        r.lengths = lengths
        return r.run().to(q.dtype)
