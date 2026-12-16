"""Measure rank and precision candidates on validation, separately from evaluation."""

import itertools
import json
import os
from statistics import median
from types import SimpleNamespace

import torch
from corpus_eval import encode
from depth import N, digest, flash, setup, trace
from flash_attn import flash_attn_func
from unified import distortion

from nanovllm.recoverable.packing import STREAM_MENU
from nanovllm.recoverable.stream import StreamWindow

OPTIONS = [(0, 16, 16, 0)] + list(
    itertools.product((1, 2, 3), (16, 8, 4), (16, 8, 4), (0,))
)
if os.getenv("FULL_WIDTH") == "1":
    OPTIONS += [
        (7, k, v, d)
        for k, v, d in itertools.product((16, 8, 4), (16, 8, 4), (0, 3))
        if (k, v) != (16, 16)
    ]
    OPTIONS += [(3, k, v, 3) for k, v in itertools.product((16, 8, 4), (8, 4))]


def time_graph(fn, flush):
    # Discard JIT work and ramp clocks before measuring bandwidth-sensitive kernels.
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    for _ in range(250):
        flush.zero_()
        graph.replay()
    events = []
    for _ in range(60):
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        flush.zero_()
        a.record()
        graph.replay()
        b.record()
        events.append((a, b))
    torch.cuda.synchronize()
    assert torch.isfinite(output).all()
    return median(a.elapsed_time(b) * 1000 for a, b in events)


def costs(t, geo, head):
    k, v, q = t
    b = 4
    cfg = SimpleNamespace(max_num_seqs=b, max_model_len=N, metric_bits=16)
    slots = torch.arange(b, device="cuda")
    query = q[-b:].contiguous()
    lengths = torch.full((b,), N, device="cuda", dtype=torch.int32)
    table = torch.arange(b * N // 256, device="cuda", dtype=torch.int32).view(b, -1)
    flush = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)
    keys, values = [x.repeat(b, 1, 1) for x in (k, v)]
    cu = torch.arange(b + 1, device="cuda", dtype=torch.int32) * N
    results = []
    for opt, kb, vb, delay in OPTIONS:
        if opt:
            w = StreamWindow(cfg, geo, head, opt, slots, kb, vb, delay)
            w.seal(keys, values, cu, None)
            r = w.reader
            r.q = query
            us = time_graph(r.run, flush)
            size = r.cache.memory()["persistent_cache_bytes"]
            size += r.workspace_bytes()
            if w.encoder is not None:
                size += w.encoder.numel() * w.encoder.element_size()
        else:
            us = time_graph(lambda: flash(query, keys, values, lengths, table), flush)
            size = keys.numel() * 4
        print(opt, kb, vb, delay, us, size, flush=True)
        results.append((us, size))
    return results


@torch.inference_mode()
def main():
    args, model, read = setup()
    src = args.out.parent / "kl"
    geos = torch.load(src / "metric_geo.pt", weights_only=True)
    heads = torch.load(src / "fit.pt", weights_only=True)["heads"]
    ids = read("validation", 2 * N)[N:]
    traces, _ = trace(model, ids)
    timing = costs(traces[0], geos[0], heads[0])
    rows = []
    for i, ((k, v, q), g, head) in enumerate(zip(traces, geos, heads, strict=True)):

        def attn(a, b, q=q):
            return flash_attn_func(q[None], a[None], b[None], causal=True)[0].float()

        y = attn(k, v)
        wo = model.model.layers[i].self_attn.o_proj.weight.float()
        norm = distortion(head, q, y).sum().clamp_min(1e-20)
        out_norm = (y.flatten(1) @ wo.T).square().sum().clamp_min(1e-20)

        def pages(t, stop):
            return t[256:stop].view(-1, 256, 8, 128).permute(2, 0, 1, 3)

        def restore(t, x, stop):
            return torch.cat((t[:256], x.permute(1, 2, 0, 3).flatten(0, 1), t[stop:]))

        options = []
        for (opt, kb, vb, delay), (us, size) in zip(OPTIONS, timing, strict=True):
            m = o = 0.0
            if opt:
                stop = N - 256 * (delay + 1)
                ck, cv = encode(
                    pages(k, stop), pages(v, stop), g, STREAM_MENU[opt][1], kb, vb
                )
                error = attn(restore(k, ck, stop), restore(v, cv, stop)) - y
                m = (distortion(head, q, error).sum() / norm).item()
                o = ((error.flatten(1) @ wo.T).square().sum() / out_norm).item()
            options.append(
                {
                    "opt": opt,
                    "delay": delay,
                    "k": kb,
                    "v": vb,
                    "metric": m,
                    "projected": o,
                    "us": us,
                    "bytes": size,
                }
            )
        rows.append(options)
        print("sensitivity", i, flush=True)
    (args.out / "candidates.json").write_text(
        json.dumps({"hash": digest(ids), "rows": rows}, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
