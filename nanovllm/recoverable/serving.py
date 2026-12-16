"""Single-GPU fixed-batch cache for nano-vLLM's Qwen3 runner."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from .kernels import Reader
from .packing import PAGE, STREAM_MENU, batch_pack, metadata


@triton.jit
def _append(
    K,
    V,
    Keys,
    Payload,
    Offsets,
    Lengths,
    KS: tl.constexpr,
    VS: tl.constexpr,
    P: tl.constexpr,
):
    b = tl.program_id(0)
    pos = tl.load(Lengths + b) - 1
    if (pos < (P - 1) * 256) | (pos >= P * 256):
        return
    x = tl.arange(0, 1024)
    tl.store(Keys + (b * P * 256 + pos) * 1024 + x, tl.load(K + b * KS + x))
    off = tl.load(Offsets + (b * 8 + x // 128) * P + P - 1)
    tl.store(Payload + off + (pos % 256) * 128 + x % 128, tl.load(V + b * VS + x))


class Window:
    def __init__(self, config, geo, head, opt):
        self.b = config.max_num_seqs
        self.n = config.max_model_len
        self.geo = SimpleNamespace(**geo)
        self.base, self.rank, budget = STREAM_MENU[opt]
        self.head = head if budget else None
        k = torch.zeros(self.b, self.n, 8, 128, device="cuda", dtype=torch.bfloat16)
        c = batch_pack(k, k, self.geo, self.base, self.rank, bounds=False)
        route = metadata(c, k, head) if budget else None
        self.reader = Reader(
            c,
            torch.empty(self.b, 16, 128, device=k.device, dtype=k.dtype),
            torch.full((self.b,), self.n, device=k.device, dtype=torch.int32),
            budget,
            0.0,
            mode="utility" if budget else "mass",
            routing=route,
            tensor_core=config.metric_mma,
        )

    def prefill(self, k, v):
        # Keep graph addresses stable across calls to generate().
        c = self.reader.cache
        keys = c.k.view(self.b, self.n, 8, 128)
        values = torch.zeros_like(keys)
        length = k.shape[0] // self.b
        keys[:, :length].copy_(k.reshape(self.b, length, 8, 128))
        values[:, :length].copy_(v.reshape(self.b, length, 8, 128))
        packed = batch_pack(keys, values, self.geo, self.base, self.rank, bounds=False)
        c.mean.copy_(packed.mean)
        c.payload.copy_(packed.payload)
        if self.head is not None:
            self.reader.features.copy_(metadata(packed, values, self.head)[1])

    def decode(self, q, k, v, lengths):
        r = self.reader
        c = r.cache
        _append[(self.b,)](
            k, v, c.k, c.payload, c.offsets, lengths, k.stride(0), v.stride(0), c.pages
        )
        r.q = q.contiguous()
        r.lengths = lengths
        return r.run().to(q.dtype)


def allocate(runner):
    cfg = runner.config
    folder = Path(cfg.metric_cache)
    allocation = json.loads((folder / "allocation.json").read_text())
    plan = allocation["plan"]
    if len(plan) != 28 or any(
        type(x) != int or not 0 <= x < len(STREAM_MENU) for x in plan
    ):
        raise ValueError("Invalid Qwen3 layer plan")
    kb = allocation.get("key_bits", [16] * 28)
    vb = allocation.get("value_bits", [cfg.metric_bits] * 28)
    if any(
        len(bits) != 28 or any(type(b) != int or b not in (4, 8, 16) for b in bits)
        for bits in (kb, vb)
    ):
        raise ValueError("Mixed precision needs 28 valid key and value widths")
    if "key_bits" in allocation or "value_bits" in allocation:
        if not cfg.metric_stream or cfg.metric_bits != 16:
            raise ValueError(
                "Mixed plans require metric_stream=True and no global metric_bits override"
            )
        if any(
            not opt and (k != 16 or v != 16)
            for opt, k, v in zip(plan, kb, vb, strict=True)
        ):
            raise ValueError("Dense layers require BF16")
    delays = allocation.get("delay_pages", [0] * 28)
    if len(delays) != 28 or any(
        type(x) != int or x < 0 or x + 2 >= cfg.max_model_len // PAGE for x in delays
    ):
        raise ValueError("Leave at least one page for packed history")
    for opt, delay in zip(plan, delays, strict=True):
        if (opt == 7 or delay) and not cfg.metric_stream:
            raise ValueError("Full width and delayed sealing need streaming")
        if delay and STREAM_MENU[opt][2]:
            raise ValueError("Delayed sealing requires a fixed rank")
    if "epsilon" in allocation:
        from safetensors.torch import load_file

        state = load_file(folder / "codec.safetensors", device="cuda")
        geos, heads = [], []
        for i, opt in enumerate(plan):
            _, rank, budget = STREAM_MENU[opt]
            g, h = {}, {}
            if rank and rank != 128:
                g = {key: state[f"{i}.{key}"] for key in ("encoder", "decoder")}
                if (
                    g["encoder"].shape != (8, 128, rank)
                    or g["decoder"].shape != (8, rank, 128)
                    or any(x.dtype != torch.float32 for x in g.values())
                ):
                    raise ValueError("Invalid codec dimensions or dtype")
                h["eps"] = float(allocation["epsilon"][str(i)])
                if budget:
                    h.update({key: state[f"{i}.{key}"] for key in ("basis", "weight")})
                    if (
                        h["basis"].shape != (128, 32)
                        or h["basis"].dtype != torch.float32
                    ):
                        raise ValueError("Invalid routing basis")
            geos.append(g)
            heads.append(h)
    else:
        geos = torch.load(
            folder / "metric_geo.pt", map_location="cuda", weights_only=True
        )
        heads = torch.load(folder / "fit.pt", map_location="cuda", weights_only=True)[
            "heads"
        ]
    cfg.num_kvcache_blocks = cfg.max_num_seqs * (cfg.max_model_len // PAGE)
    if cfg.metric_stream:
        from .stream import StreamWindow

        runner.metric_slots = torch.arange(
            cfg.max_num_seqs, device="cuda", dtype=torch.long
        )
    layers = [m for m in runner.model.modules() if hasattr(m, "k_cache")]
    for m, opt, g, h, key_width, value_width, delay in zip(
        layers, plan, geos, heads, kb, vb, delays, strict=True
    ):
        if opt:
            m.window = (
                StreamWindow(
                    cfg, g, h, opt, runner.metric_slots, key_width, value_width, delay
                )
                if cfg.metric_stream
                else Window(cfg, g, h, opt)
            )
        else:
            m.k_cache, m.v_cache = torch.empty(
                2,
                cfg.num_kvcache_blocks,
                PAGE,
                8,
                128,
                device="cuda",
                dtype=torch.bfloat16,
            )
