"""Compare complete dynamic heads, including c(h), inside CUDA graphs."""
import json
import random
import statistics
from pathlib import Path

import torch
import triton
from metric import MetricHead


def relative(y, ref):
    return ((y.double() - ref).norm() / ref.norm()).item()


def capture(fn):
    for _ in range(10):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(20):
            out = fn()
    return graph, out


@torch.inference_mode()
def run(batch, dim=4096, rank=32):
    head = MetricHead(dim, rank).cuda().bfloat16()
    h, u = torch.randn(2, batch, dim, dtype=torch.bfloat16, device="cuda")
    funcs = {"torch": lambda: head(h, u), "triton": lambda: head.triton_forward(h, u)}
    if batch % 16 == 0 and rank == 32 and dim % 64 == 0:
        funcs["tiled"] = lambda: head.triton_forward(h, u, tiled=True)
    graphs = {name: capture(fn) for name, fn in funcs.items()}
    errors = {name: [] for name in funcs}
    v, w = head.basis.double().T, head.coeff.weight.double()
    for step in range(3):
        h.normal_()
        u.normal_()
        if step == 2:
            h.zero_()
        ref = (h.double() @ w.T).square() * (u.double() @ v)
        ref = ref @ v.T + head.eps * u.double()
        if batch == 1 and step == 0:
            dense = (v * (h.double() @ w.T).square()) @ v.T
            dense.diagonal().add_(head.eps)
            torch.testing.assert_close(ref, u.double() @ dense, atol=1e-10, rtol=1e-10)
        for name, (graph, out) in graphs.items():
            graph.replay()
            err = relative(out, ref)
            if not err < 0.02 or not ((out.double() * u.double()).sum(-1) > 0).all():
                raise AssertionError((name, step, err))
            errors[name].append(err)
    h.normal_()
    times = {name: [] for name in funcs}
    order = list(funcs)
    for rep in range(13):
        random.shuffle(order)
        for name in order:
            replay = graphs[name][0].replay
            for _ in range(5):
                replay()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(50):
                replay()
            end.record()
            end.synchronize()
            if rep >= 4:
                times[name].append(start.elapsed_time(end) * 1000 / (50 * 20))
    medians = {k: statistics.median(t) for k, t in times.items()}
    return dict(batch=batch, dim=dim, rank=rank, eps=head.eps, relative_errors=errors,
                median_us=medians, samples_us=times, speedup={k: medians["torch"]/t for k, t in medians.items()})


if __name__ == "__main__":
    torch.manual_seed(42)
    random.seed(42)
    results = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for batch in [1, 4, 16, 64, 256]:
            result = run(batch)
            print(batch, result["median_us"], result["speedup"], flush=True)
            results.append(result)
        print("Tail masks", run(3, 513, 17)["relative_errors"])
    Path(__file__).with_name("results.json").write_text(json.dumps(dict(
        device=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
        dtype="bf16", results=results), indent=2) + "\n")
