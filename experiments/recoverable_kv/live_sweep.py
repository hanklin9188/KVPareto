"""Time complete B24 graph replay with all 24 slots populated."""

from statistics import median

import torch

from active_bench import load
from active_graph import Active
from interleave import B, P
from portable_search import save


@torch.inference_mode()
def main():
    root, e, data = load()
    windows = [m.self_attn.attn.window for m in e.model_runner.model.model.layers]
    orig = [m.self_attn.attn.forward for m in e.model_runner.model.model.layers]
    configs = [
        (False, False, 8),
        (True, False, 8),
        (False, True, 8),
        (True, True, 8),
        (True, True, 4),
        (False, True, 4),
    ]
    graphs = []
    for linear, direct, warps in configs:
        for layer, w, f in zip(
            e.model_runner.model.model.layers, windows, orig, strict=True
        ):
            layer.self_attn.attn.forward = f
            w.reader.linear, w.reader.direct, w.reader.warps = linear, direct, warps
        u = Active(e, ["exit"])
        graphs.append(u.bank["exit", B])
    u.run(data, "tile")
    g = u.g
    g["input_ids"].copy_(data[:, P])
    g["positions"].fill_(P)
    g["context_lens"].fill_(P + 1)
    out = []
    for graph in graphs:
        graph.replay()
        out.append(g["outputs"].clone())
    print([(o - out[0]).abs().max().item() for o in out], flush=True)
    times = [[] for _ in graphs]
    for i in range(6):
        for j in range(len(graphs)):
            k = (i + j) % len(graphs)
            a, z = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(8):
                graphs[k].replay()
            z.record()
            z.synchronize()
            times[k].append(a.elapsed_time(z) / 8)
    for c, t in zip(configs, times, strict=True):
        print(c, median(t[1:]), flush=True)
    save(
        root / "sweep.json",
        [
            {"config": c, "times": t, "max_abs": (o - out[0]).abs().max().item()}
            for c, t, o in zip(configs, times, out, strict=True)
        ],
    )


if __name__ == "__main__":
    main()
