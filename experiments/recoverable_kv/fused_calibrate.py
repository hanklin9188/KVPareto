"""Profile real packed prefill writes and graph decode, then score the resulting codes."""

import json
from statistics import median
from types import SimpleNamespace

import torch
from nanovllm.layers.attention import store_kvcache
from nanovllm.recoverable.stream import StreamWindow

from calibration import N, digest, flash, setup, trace
from corpus_eval import encode
from fused_layout import ROOT, layout
from fused_page import FusedWindow
from hash_groups import unpack
from hash_study import outputs, pages, write

B = 4
L = 8064


def time_us(fn, flush):
    for _ in range(4):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    # Ramp clocks again after every JIT compilation before collecting timings.
    for _ in range(250):
        flush.zero_()
        graph.replay()
    events = []
    for _ in range(31):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        flush.zero_()
        start.record()
        graph.replay()
        end.record()
        events.append((start, end))
    torch.cuda.synchronize()
    return median(a.elapsed_time(b) * 1000 for a, b in events[6:])


def profile(t, g, config, flush, *, hf=None):
    n, kb, vb, delay = config
    k, v, q = t
    slots = torch.arange(B, device="cuda")
    q = q[-B:].contiguous()
    lengths = torch.full((B,), L + 1, dtype=torch.int32, device="cuda")
    cu = torch.arange(B + 1, device="cuda", dtype=torch.int32) * L
    keys, vals = [x[:L].repeat(B, 1, 1) for x in (k, v)]
    # Native V is a view of the combined QKV projection.
    width = (q.size(1) + 16) * 128
    view = torch.empty((B * L, width), dtype=v.dtype, device="cuda")[:, -1024:].view(
        -1, 8, 128
    )
    view.copy_(vals)
    vals = view
    dk, dv = [x[L : L + B].contiguous() for x in (k, v)]
    if n == 256 and kb == vb == 16:
        table = torch.arange(B * 32, device="cuda", dtype=torch.int32).view(B, 32)
        buf = torch.empty((2, B * 32, 256, 8, 128), dtype=v.dtype, device="cuda")
        mapping = (
            torch.arange(N, device="cuda", dtype=torch.int32).repeat(B, 1)
            + torch.arange(B, device="cuda", dtype=torch.int32)[:, None] * N
        )
        idx = mapping[:, :L].contiguous().flatten()
        last = mapping[:, L].contiguous()

        def seal():
            store_kvcache(keys, vals, *buf, idx)

        def decode():
            store_kvcache(dk, dv, *buf, last)
            return flash(q, *buf, lengths, table)

        size = buf.nbytes
    else:
        window = (
            FusedWindow(slots, config, g, group=q.size(1) // 8)
            if n < 256
            else StreamWindow(
                SimpleNamespace(max_num_seqs=B, max_model_len=N, hf_config=hf),
                slots,
                kb,
                vb,
                delay,
            )
        )

        if hf is not None:
            window.skip_empty = True
            if n < 256:
                window.rolling = True
            else:
                window.reader.linear = window.reader.direct = True

        def seal():
            window.seal(keys, vals, cu, None)

        def decode():
            return window.decode(q, dk, dv, lengths)

        size = window.reader.cache.memory()["persistent_cache_bytes"]
    pack = time_us(seal, flush)
    read = time_us(decode, flush)
    assert torch.isfinite(decode()).all()
    return {
        "layout": config,
        "pack_us": pack,
        "decode_us": read,
        "bytes": size,
        "vectors": (2 + delay) * 256 + (30 - delay) * n,
    }


def expanded(w):
    n = w.n
    j = torch.arange(256, device=w.k.device)
    index = (
        j // (256 // n)
        if n <= 128
        else torch.where(j < 2 * (256 - n), j // 2, j - (256 - n))
    )
    result = []
    for code, scale, bits in [(w.k, w.ks, w.kb), (w.v, w.vs, w.vb)]:
        s = None if scale is None else scale.unsqueeze(-2 if code is w.k else -1)
        values = unpack((code, s), bits)
        result.append(values.index_select(3, index).flatten(2, 3).transpose(1, 2))
    return result


def reconstruct(t, g, config):
    k, v, _ = t
    n, kb, vb, delay = config
    stop = (31 - delay) * 256
    if n == 256:
        a, b = encode(pages(k, stop), pages(v, stop), kb, vb)
        history = [x.flatten(1, 2).transpose(0, 1) for x in (a, b)]
    else:
        w = FusedWindow(torch.arange(1, device="cuda"), config, g)
        w.seal(
            k[:L], v[:L], torch.tensor([0, L], device="cuda", dtype=torch.int32), None
        )
        history = [x[0] for x in expanded(w)]
    return [
        torch.cat([x[:256], y.to(x.dtype), x[stop:]])
        for x, y in zip((k, v), history, strict=True)
    ]


@torch.inference_mode()
def main():
    args, model, read = setup()
    ids = read("validation", 2 * N)
    state = torch.load(args.out / "geometry.pt", map_location="cuda", weights_only=True)
    assert state["hash"] == digest(ids[:N])
    gs = state["layers"]
    ts, _ = trace(model, ids[N:])
    eligible = json.loads((ROOT / "selective/plans.json").read_text())["eligible"]
    compact = layout(args.out, "fused3")
    cache = {}
    rows = []
    flush = torch.empty(128 * 1024**2, dtype=torch.uint8, device="cuda")
    for i, t in enumerate(ts):
        k, v, q = t
        ref = outputs(q, k, v)
        w = model.model.layers[i].self_attn.o_proj.weight.float()
        norm = (ref @ w.T).square().sum()
        options = [
            (n, kb, vb, 0)
            for n in (256, 224, 192, 128, 64, 32)
            for kb, vb in ((16, 16), (8, 8), (8, 4), (4, 8), (4, 4))
        ]
        options.extend(
            (n, *compact[i][1:])
            for n in ((256, 224, 192, 128) if i in eligible else (256,))
        )
        row = []
        base = outputs(q, *reconstruct(t, gs[i], (256, *compact[i][1:])))
        for config in dict.fromkeys(options):
            if config not in cache:
                cache[config] = profile(ts[0], gs[0], config, flush)
                print(config, cache[config], flush=True)
            y = outputs(q, *reconstruct(t, gs[i], config))
            row.append(
                dict(
                    cache[config],
                    projected=(((y - ref) @ w.T).square().sum() / norm).item(),
                    delta=(((y - base) @ w.T).square().sum() / norm).item(),
                )
            )
        rows.append(row)
        print("layer", i, flush=True)
    write(
        args.out / "fused_grid.json",
        {"hash": digest(ids[N:]), "gpu": torch.cuda.get_device_name(), "rows": rows},
    )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
