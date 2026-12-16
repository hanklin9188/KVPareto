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
    H: tl.constexpr,
    D: tl.constexpr,
    Rope=None,
    Positions=None,
    DecodeSlots=None,
):
    # Prefill loads from packed QKV. On rollover load only the previous tail.
    b, h = tl.program_id(0), tl.program_id(1)
    t, d = tl.arange(0, 256), tl.arange(0, D)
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
            K + (begin + token[:, None]) * KS + h * D + d[None, :], valid[:, None], 0
        )
        if Rope is not None:
            # Rotate each complete head before both consumers. Each CTA owns
            # its K slice and reads both halves before overwriting it.
            pos = tl.load(Positions + begin + token, valid, 0)
            freq = pos[:, None] * D + d[None, :] % (D // 2)
            cos = tl.load(Rope + freq)
            sin = tl.load(Rope + freq + D // 2)
            partner = (d + D // 2) % D
            other = tl.load(
                K + (begin + token[:, None]) * KS + h * D + partner[None, :],
                valid[:, None],
                0,
            )
            rotated = k.to(tl.float32) * cos + other.to(tl.float32) * tl.where(
                d[None, :] < D // 2, -sin, sin
            )
            k = rotated.to(tl.bfloat16)
            tl.debug_barrier()
            tl.store(
                K + (begin + token[:, None]) * KS + h * D + d[None, :],
                k,
                valid[:, None],
            )
        edge_page = (page == 0) | ((page + E - 1) * 256 >= length)
        if KB == 16:
            tl.store(
                Keys + ((slot * P * 256 + token[:, None]) * H + h) * D + d[None, :],
                k,
                valid[:, None],
            )
        else:
            if edge_page:
                edge_token = (
                    slot * E + tl.where(page == 0, 0, 1 + (page - 1) % (E - 1))
                ) * 256 + t
                tl.store(Keys + (edge_token[:, None] * H + h) * D + d[None, :], k)
        v = tl.load(
            V + (begin + token[:, None]) * VS + h * D + d[None, :], valid[:, None], 0
        )
        if (page == 0) | ((page + E - 1) * 256 >= length):
            edge = (
                (slot * H + h) * E + tl.where(page == 0, 0, 1 + (page - 1) % (E - 1))
            ) * (256 * D)
            tl.store(Edges + edge + t[:, None] * D + d[None, :], v)
            idx = (slot * H + h) * P + page
            tl.store(Packed + idx, 0)
            tl.store(Offsets + idx, edge)
            return
    else:
        slot = b if DecodeSlots is None else tl.load(DecodeSlots + b)
        pos = tl.load(Lengths + b) - 1
        if (pos < E * 256) | (pos % 256 != 0):
            return
        page = pos // 256 - (E - 1)
        ring = 1 + (page - 1) % (E - 1)
        if KB != 16:
            k = tl.load(
                Keys + (((slot * E + ring) * 256 + t[:, None]) * H + h) * D + d[None, :]
            )
        v = tl.load(
            Edges
            + ((slot * H + h) * E + ring) * (256 * D)
            + t[:, None] * D
            + d[None, :]
        )
    idx = (slot * H + h) * P + page
    ci = (slot * H + h) * (P - E) + page - 1
    if KB != 16:
        _pack(k, KeyCodes, KeyScales, ci, t, d, D, KB)
    _pack(v, Codes, Scales, ci, t, d, D, BITS, True)
    tl.store(Offsets + idx, ci * (256 * D))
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
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    BH: tl.constexpr,
    Slots=None,
):
    b = tl.program_id(0)
    pos = tl.load(Lengths + b) - 1
    if pos < 0:
        return
    slot = b if Slots is None else tl.load(Slots + b)
    page = pos // 256
    x = tl.arange(0, BLOCK)
    valid = x < H * D
    if KB == 16:
        physical = slot * P * 256 + pos
    else:
        physical = (
            slot * E + tl.where(page == 0, 0, 1 + (page - 1) % (E - 1))
        ) * 256 + pos % 256
    tl.store(Keys + physical * H * D + x, tl.load(K + b * KS + x, valid, 0), valid)
    edge = (
        (slot * H + x // D) * E + tl.where(page == 0, 0, 1 + (page - 1) % (E - 1))
    ) * (256 * D)
    tl.store(
        Edges + edge + pos % 256 * D + x % D, tl.load(V + b * VS + x, valid, 0), valid
    )
    if pos % 256 == 0:
        ring = tl.where(page == 0, 0, 1 + (page - 1) % (E - 1))
        h = tl.arange(0, BH)
        tl.store(
            Offsets + (slot * H + h) * P + page,
            ((slot * H + h) * E + ring) * (256 * D),
            h < H,
        )
        tl.store(Packed + (slot * H + h) * P + page, 0, h < H)


class StreamWindow:
    def __init__(self, cfg, slots, key_bits, value_bits, delay_pages=0):
        b, p = cfg.max_num_seqs, cfg.max_model_len // 256
        hf = getattr(cfg, "hf_config", None)
        h = getattr(hf, "num_key_value_heads", 8)
        d = getattr(hf, "head_dim", 128)
        qh = getattr(hf, "num_attention_heads", 16)
        self.h, self.d = h, d
        edges = 2 + delay_pages
        if not 2 <= edges < p:
            raise ValueError("Unsupported history window")
        bits = value_bits
        self.slots = slots

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(shape, device="cuda", dtype=dtype)

        bf = torch.bfloat16
        c = PackedCache(
            zeros(b, p if key_bits == 16 else edges, 256, h, d, dtype=bf),
            zeros(b, h, edges, 256, d, dtype=bf),
            zeros(b, h, p, dtype=torch.int64),
            zeros(b, h, p, dtype=torch.int32),
            pages=p,
            edges=edges,
            key_bits=key_bits,
            bits=bits,
        )
        if key_bits != 16:
            c.key_codes = zeros(
                b,
                h,
                p - edges,
                256,
                d if key_bits == 8 else d // 2,
                dtype={8: torch.int8, 4: torch.uint8}[key_bits],
            )
            c.key_scales = zeros(b, h, p - edges, d)
        c.codes = zeros(
            b,
            h,
            p - edges,
            256,
            d // 2 if bits == 4 else d,
            dtype={16: bf, 8: torch.int8, 4: torch.uint8}[bits],
        )
        c.scales = zeros(b, h, p - edges, 256) if bits < 16 else None
        self.reader = Reader(
            c,
            zeros(b, qh, d, dtype=bf),
            torch.full((b,), p * 256, device="cuda", dtype=torch.int32),
        )

    def seal(self, k, v, cu, lengths, rope=None, positions=None):
        reader = self.reader
        c = reader.cache
        h = self.h
        grid = (cu.numel() - 1, h, c.pages) if cu is not None else (len(lengths), h, 1)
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
            self.h,
            self.d,
            rope,
            positions,
            getattr(self, "decode_slots", None) if cu is None else None,
            num_warps=8,
        )

    def prefill(self, k, v):
        self.seal(k, v, get_context().cu_seqlens_q, None)

    def decode(self, q, k, v, lengths):
        r = self.reader
        c = r.cache
        slots = getattr(self, "decode_slots", None)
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
            self.h,
            self.d,
            triton.next_power_of_2(self.h * self.d),
            triton.next_power_of_2(self.h),
            slots,
        )
        r.q = q.contiguous()
        r.lengths = lengths
        return r.run(slots, getattr(self, "skip_empty", False)).to(q.dtype)
