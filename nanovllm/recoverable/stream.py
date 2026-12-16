"""Stable per-request arenas with BF16 edges and a rolling, sealable tail."""

import torch
import triton
import triton.language as tl

from nanovllm.utils.context import get_context

from .kernels import Reader
from .packing import STREAM_MENU, PackedCache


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
        restored = z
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
        restored = (q.to(tl.float32) * broadcast).to(tl.bfloat16)
    return restored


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
    Ranks,
    Mean,
    Encoder,
    Decoder,
    Basis,
    Features,
    KS: tl.constexpr,
    VS: tl.constexpr,
    P: tl.constexpr,
    E: tl.constexpr,
    R: tl.constexpr,
    BASE: tl.constexpr,
    BITS: tl.constexpr,
    EPS: tl.constexpr,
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
            tl.store(Ranks + idx, 0)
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
    if R == 128:
        _pack(v, Codes, Scales, ci, t, d, 128, BITS, True)
        tl.store(Offsets + idx, ci * 32768)
        tl.store(Ranks + idx, 128)
    else:
        mu = tl.sum(v.to(tl.float32), 0) * (1.0 / 256)
        tl.store(Mean + idx * 128 + d, mu)
        x = v.to(tl.float32) - mu[None, :]
        r = tl.arange(0, R)
        enc = tl.load(Encoder + (h * 128 + d[:, None]) * R + r[None, :])
        z = tl.dot(x.to(tl.bfloat16), enc).to(tl.bfloat16)
        off = ci * 256 * R
        restored = _pack(z, Codes, Scales, ci, t, r, R, BITS)
        tl.store(Offsets + idx, off)
        tl.store(Ranks + idx, R)
        if Features is not None:
            # Difference of squared projection errors for base and corrected pages.
            u = tl.arange(0, 32)
            basis = tl.load(Basis + d[:, None] * 32 + u[None, :])
            dec = tl.load(Decoder + (h * R + r[:, None]) * 128 + d[None, :]).to(
                tl.bfloat16
            )
            base = tl.where(r[None, :] < BASE, restored, 0.0).to(tl.bfloat16)
            e0 = x - tl.dot(base, dec)
            e1 = x - tl.dot(restored, dec)
            a0 = tl.dot(e0.to(tl.bfloat16), basis)
            a1 = tl.dot(e1.to(tl.bfloat16), basis)
            tl.store(Features + idx * 33 + u, tl.sum(a0 * a0 - a1 * a1, 0) / 256)
            tl.store(
                Features + idx * 33 + 32,
                EPS * tl.sum(tl.sum(e0 * e0 - e1 * e1, 1), 0) / 256,
            )


@triton.jit
def _write(
    KB: tl.constexpr,
    K,
    V,
    Keys,
    Edges,
    Offsets,
    Ranks,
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
        tl.store(Ranks + (b * 8 + h) * P + page, 0)


class StreamWindow:
    def __init__(
        self, cfg, geo, head, opt, slots, key_bits=16, value_bits=None, delay_pages=0
    ):
        b, p = cfg.max_num_seqs, cfg.max_model_len // 256
        base, r, budget = STREAM_MENU[opt]
        edges = 2 + delay_pages
        if not 2 <= edges < p or (delay_pages and budget):
            raise ValueError("Unsupported history window")
        bits = value_bits or cfg.metric_bits
        self.slots = slots
        self.encoder = (
            None if r == 128 else geo["encoder"][:, :, :r].bfloat16().contiguous()
        )
        self.basis = head["basis"].bfloat16().contiguous() if budget else None
        self.eps = head.get("eps", 0.0)

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(shape, device="cuda", dtype=dtype)

        bf = torch.bfloat16
        c = PackedCache(
            zeros(b, p if key_bits == 16 else edges, 256, 8, 128, dtype=bf),
            zeros(b, 8, edges, 256, 128, dtype=bf),
            zeros(b, 8, p, dtype=torch.int64),
            zeros(b, 8, p, dtype=torch.int32),
            zeros(0) if r == 128 else geo["decoder"][:, :r].contiguous(),
            zeros(0) if r == 128 else zeros(b, 8, p, 128),
            torch.ones(b, 8, p, device="cuda", dtype=torch.float32),
            zeros(b, 8, p),
            p * 256,
            8,
            128,
            p,
            256,
            base,
            r,
            has_bounds=False,
            edges=edges,
        )
        c.key_bits = key_bits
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
        c.bits = bits
        c.codes = zeros(
            b,
            8,
            p - edges,
            256,
            r // 2 if bits == 4 else r,
            dtype={16: bf, 8: torch.int8, 4: torch.uint8}[bits],
        )
        c.scales = zeros(b, 8, p - edges, 256 if r == 128 else r) if bits < 16 else None
        route = (head["weight"], zeros(b * 8, p, 33)) if budget else None
        self.reader = Reader(
            c,
            zeros(b, 16, 128, dtype=bf),
            torch.full((b,), p * 256, device="cuda", dtype=torch.int32),
            budget,
            0.0,
            mode="utility" if budget else "mass",
            routing=route,
            tensor_core=True,
            fused=(r == 128),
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
            c.ranks,
            c.mean,
            self.encoder,
            c.decoder,
            self.basis,
            reader.features,
            k.stride(0),
            v.stride(0),
            c.pages,
            c.edges,
            c.max_rank,
            c.base_rank,
            c.bits,
            self.eps,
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
            c.ranks,
            lengths,
            k.stride(0),
            v.stride(0),
            c.pages,
            c.edges,
        )
        r.q = q.contiguous()
        r.lengths = lengths
        return r.run().to(q.dtype)
