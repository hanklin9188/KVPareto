"""Qwen3-0.6B depth allocation and fixed-window, batch-one graph decoding."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch
from benchmark import dense_attention
from cache import fit_geometry, pack_cache
from flash_attn import flash_attn_with_kvcache
from kernels import Reader
from snapshot import tokens_from_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

N, PAGE, STEPS = 8192, 256, 128
START = N - STEPS
MENU = [
    (0, 0, 0),
    (16, 16, 0),
    (32, 32, 0),
    (64, 64, 0),
    (16, 64, 1),
    (16, 64, 4),
    (32, 64, 4),
]


def trace(model, ids):
    queries, hooks = [], []
    cos, sin = model.model.rotary_emb(
        model.model.embed_tokens(ids[None]), torch.arange(N, device="cuda")[None]
    )

    def capture(module, inputs, output):
        q = output[:, -STEPS:].transpose(1, 2)
        rotated, _ = apply_rotary_pos_emb(q, q, cos[:, -STEPS:], sin[:, -STEPS:])
        queries.append(rotated[0].transpose(0, 1).contiguous())

    for layer in model.model.layers:
        hooks.append(layer.self_attn.q_norm.register_forward_hook(capture))
    try:
        result = model.model(ids[None], use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    return [
        (
            c.keys[0].transpose(0, 1).contiguous(),
            c.values[0].transpose(0, 1).contiguous(),
            q,
        )
        for c, q in zip(result.past_key_values.layers, queries, strict=True)
    ], result.last_hidden_state


def pack(k, v, geo, base, rank):
    cache = pack_cache(
        k,
        v,
        geo,
        page_size=PAGE,
        base_rank=base,
        force_rank=rank,
        candidates=tuple(sorted({base, rank})),
        dense_edges=True,
    )
    cache.decoder = cache.decoder[:, :rank].contiguous()
    cache.max_rank = rank
    return cache


def flash(q, k, v, lengths, table):
    return flash_attn_with_kvcache(
        q[:, None],
        k.view(-1, PAGE, 8, 128),
        v.view(-1, PAGE, 8, 128),
        cache_seqlens=lengths,
        block_table=table,
        causal=True,
    )[:, 0]


def latency(fn, scrub):
    for _ in range(5):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _captured_output = fn()
    events = []
    for _ in range(30):
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        scrub.zero_()
        a.record()
        graph.replay()
        b.record()
        events.append((a, b))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1000 for a, b in events[10:])


def sweep(traces, geos, model):
    lengths = torch.arange(START + 1, N + 1, device="cuda", dtype=torch.int32)
    table = torch.arange(N // PAGE, device="cuda", dtype=torch.int32)[None]
    scrub = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)
    rows = []
    for i, (k, v, q) in enumerate(traces):
        weight = model.model.layers[i].self_attn.o_proj.weight.float()
        original = dense_attention(k, v, q, lengths)
        denom = (original.flatten(1) @ weight.T).norm()
        dense_bytes = 2 * k.numel() * k.element_size()
        options = []
        for base, rank, budget in MENU:
            if rank:
                cache = pack(k, v, geos[i], base, rank)
                size = cache.memory()["persistent_cache_bytes"]
                reader = Reader(cache, q, lengths, budget, 0.0, mode="mass")
                output = reader.run()
                error = (
                    (output - original).flatten(1) @ weight.T
                ).norm().item() / denom.item()
                fn = Reader(cache, q[-1:], lengths[-1:], budget, 0.0, mode="mass").run
            else:
                error, size = 0.0, dense_bytes
                fn = lambda q=q, k=k, v=v: flash(q[-1:], k, v, lengths[-1:], table)
            options.append(
                {
                    "base": base,
                    "rank": rank,
                    "budget": budget,
                    "error": error,
                    "ratio": size / dense_bytes,
                    "us": latency(fn, scrub),
                }
            )
        rows.append(options)
        print(i, [round(o["error"], 3) for o in options], flush=True)
    return rows


def choose(rows, rms=0.05, max_layer=0.12, ratio=0.95):
    # Exact search on conservative integer grids. Pareto prune by error and bytes.
    states = {(0, 0): (0.0, [])}
    for options in rows:
        new = {}
        for (err, mem), (cost, path) in states.items():
            for i, o in enumerate(options):
                e = err + math.ceil(o["error"] ** 2 * 10000)
                m = mem + math.ceil(o["ratio"] * 1000)
                if e > round(rms**2 * 10000 * len(rows)) or o["error"] > max_layer:
                    continue
                value = cost + o["us"]
                if (e, m) not in new or value < new[e, m][0]:
                    new[e, m] = value, path + [i]
        states = {}
        best = {}
        for e, m in sorted(new):
            if new[e, m][0] < best.get(m, float("inf")):
                states[e, m] = new[e, m]
                best[m] = new[e, m][0]
    valid = [v for (e, m), v in states.items() if m <= ratio * 1000 * len(rows)]
    return min(valid)[1] if valid else [0] * len(rows)


def pooled(rows):
    # Identical kernel shapes across layers. Reduce sensitivity to clock outliers.
    costs = [statistics.median(o["us"] for o in group) for group in zip(*rows)]
    return choose([[dict(o, us=t) for o, t in zip(row, costs)] for row in rows])


def setup(decode=False, *, long_context=False):
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    if long_context:
        p.add_argument("--long", action="store_true")
    if decode:
        p.add_argument("--replicate", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    cfg = model.config
    assert (
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        cfg.num_attention_heads,
        cfg.head_dim,
    ) == (28, 8, 16, 128)

    def read(split, count):
        return tokens_from_file(args.data / f"wikitext-{split}.arrow", tok, count)

    return args, model, read


def digest(ids):
    return hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def calibrate():
    args, model, read = setup()
    out = args.out
    train = read("train", N)
    val = read("validation", N)
    traces, _ = trace(model, train)
    lengths = torch.arange(START + 1, N + 1, device="cuda", dtype=torch.int32)
    geos = [
        fit_geometry(k, v, q, lengths, layer.self_attn.o_proj.weight)
        for (k, v, q), layer in zip(traces, model.model.layers)
    ]
    del traces
    torch.save([vars(g) for g in geos], out / "geo.pt")
    rows = sweep(trace(model, val)[0], geos, model)
    report = {
        "menu": MENU,
        "train": digest(train),
        "validation": digest(val),
        "rows": rows,
    }
    (out / "validation.json").write_text(json.dumps(report, indent=2))
    print(choose(rows), pooled(rows))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        calibrate()
