"""Real-QKV snapshot ablation. Measures attention only, never model tokens/s."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from flash_attn import flash_attn_with_kvcache

from cache import fit_geometry, pack_cache
from kernels import Reader


@torch.no_grad()
def dense_attention(k, v, q, lengths):
    group = q.shape[1] // k.shape[1]
    scores = torch.einsum("bhd,nhd->bhn", q.float(), k.float().repeat_interleave(group, 1)) * k.shape[-1] ** -0.5
    valid = torch.arange(len(k), device=k.device)[None, :] < lengths[:, None]
    scores.masked_fill_(~valid[:, None], -torch.inf)
    return torch.einsum("bhn,nhd->bhd", scores.softmax(-1), v.float().repeat_interleave(group, 1))


def timing(fn, flush, repeats=5, iterations=100):
    for _ in range(10):
        result = fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    # Sustained replay avoids reporting a cold power-state reference as speedup.
    for _ in range(2000):
        graph.replay()
    torch.cuda.synchronize()
    samples = {}
    # Alternate ordering across rounds to reduce systematic clock/order bias.
    modes = [("graph_hot", graph.replay, False), ("eager_hot", fn, False),
             ("graph_flushed", graph.replay, True)]
    for repeat in range(repeats):
        for name, call, cold in (modes if repeat % 2 == 0 else reversed(modes)):
            count = min(iterations, 20) if cold else iterations
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(count if cold else 1)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in starts]
            torch.cuda.synchronize()
            wall_start = time.perf_counter()
            if cold:
                for start, end in zip(starts, ends):
                    flush.zero_()
                    start.record()
                    call()
                    end.record()
            else:
                starts[0].record()
                for _ in range(count):
                    call()
                ends[0].record()
            torch.cuda.synchronize()
            wall_us = (time.perf_counter() - wall_start) * 1e6 / count
            us = sum(start.elapsed_time(end) for start, end in zip(starts, ends)) * 1000 / count
            samples.setdefault(name, []).append({"gpu_timeline_us": us, "wall_us": wall_us})
    # Keep capture output alive for the lifetime of the captured graph.
    del result
    return {name: {"median_us": statistics.median(s["gpu_timeline_us"] for s in values),
                   "samples": values} for name, values in samples.items()}


def traffic(reader):
    """Logical payload reads; NOT hardware DRAM counters or GQA-aware FA traffic."""
    c = reader.cache
    ranks = c.ranks.cpu().view(c.heads, c.pages)
    queue = reader.queue.cpu()
    lengths = reader.lengths.cpu()
    dense, actual = 0, 0
    for row in range(reader.rows):
        kv = (row % reader.hq) // (reader.hq // c.heads)
        length = int(lengths[row // reader.hq])
        dense += 2 * length * c.dim * 2
        for page in range(c.pages):
            tokens = max(0, min(c.page_size, length - page * c.page_size))
            rank = int(ranks[kv, page])
            actual += tokens * (c.dim + (c.base_rank if rank else c.dim)) * 2
        for page in queue[row].tolist():
            if page >= 0:
                tokens = max(0, min(c.page_size, length - page * c.page_size))
                actual += tokens * (c.dim + int(ranks[kv, page]) - c.base_rank) * 2
    return {"logical_kv_payload_read_bytes": actual, "dense_per_query_head_logical_bytes": dense,
            "logical_payload_read_ratio": actual / dense,
            "excludes": "basis, metadata, intermediate buffers, cache-line effects; FA may reuse GQA reads"}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--distortions", type=float, nargs="+", default=[0.05, 0.2])
    p.add_argument("--budgets", type=int, nargs="+", default=[0, 4, 16])
    p.add_argument("--geometries", nargs="+", default=["pca", "residual"])
    p.add_argument("--tolerance", type=float, default=0.1)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--iterations", type=int, default=100)
    args = p.parse_args()
    if args.repeats < 1 or args.iterations < 1:
        raise ValueError("Positive timing counts required")
    data = torch.load(args.snapshot, weights_only=True, map_location="cpu")
    cal = {key: val.cuda() if isinstance(val, torch.Tensor) else val for key, val in data["calibration"].items()}
    test = {key: val.cuda() if isinstance(val, torch.Tensor) else val for key, val in data["test"].items()}
    k, v, q, lengths = (test[name] for name in ("k", "v", "q", "lengths"))
    weight = data["output_weight"].cuda().float()
    original = dense_attention(k, v, q, lengths)
    original_residual = original.flatten(1) @ weight.T
    geometry = {method: fit_geometry(cal["k"], cal["v"], cal["q"], cal["lengths"], weight, method=method)
                for method in args.geometries}
    dense_cache = pack_cache(k, v, next(iter(geometry.values())), page_size=256, force_rank=0)
    # FlashAttention page size must be a multiple of 256 in this installed build.
    pages, size, hk, d = dense_cache.k.shape
    dense_v = torch.zeros_like(dense_cache.k).view(-1, hk, d)
    dense_v[:len(v)] = v
    dense_v = dense_v.view_as(dense_cache.k)
    blocks = torch.arange(pages, device="cuda", dtype=torch.int32)[None].contiguous()
    query, length = q[-1:].contiguous(), lengths[-1:].contiguous()

    def flash():
        return flash_attn_with_kvcache(query[:, None], dense_cache.k, dense_v,
                                      cache_seqlens=length, block_table=blocks, causal=True)

    torch.testing.assert_close(flash()[:, 0].float(), original[-1:], atol=0.02, rtol=0.02)
    flush = torch.empty(128 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    flash_before = timing(flash, flush, args.repeats, args.iterations)
    print(json.dumps({"flash_attention": flash_before}), flush=True)
    records = []
    configurations = [(method, distortion) for method in args.geometries for distortion in args.distortions]
    random.Random(42).shuffle(configurations)
    for method, distortion in configurations:
        torch.cuda.synchronize()
        start = time.perf_counter()
        cache = pack_cache(k, v, geometry[method], page_size=256, distortion=distortion)
        torch.cuda.synchronize()
        seal_ms = (time.perf_counter() - start) * 1000
        for budget in args.budgets:
            reader = Reader(cache, q, lengths, budget, args.tolerance)
            actual = reader.run()
            error = (actual - original).norm(dim=-1).flatten()
            if not bool((error <= reader.bounds + 1e-3).all()):
                raise AssertionError("Observed attention error exceeded computed local bound")
            residual_error = (actual - original).flatten(1) @ weight.T
            quality = {
                "attention_relative_rms_error": (actual - original).norm().item() / original.norm().item(),
                "block_residual_relative_rms_error": residual_error.norm().item() / original_residual.norm().item(),
                "max_attention_l2_error": error.max().item(),
                "mean_reported_local_bound": reader.bounds.mean().item(),
                "local_bound_violations": int((error > reader.bounds + 1e-3).sum()),
                "bound_tolerance_met_fraction": (reader.bounds <= args.tolerance).float().mean().item(),
                "mean_corrections_per_query_head": reader.counts.float().mean().item(),
            }
            logical_reads = traffic(reader)
            single = Reader(cache, query, length, budget, args.tolerance)
            latency = timing(single.run, flush, args.repeats, args.iterations)
            matched_flash = timing(flash, flush, args.repeats, args.iterations)
            result = {
                "geometry": method, "distortion": distortion, "budget": budget,
                "memory": cache.memory(), "workspace_bytes": single.workspace_bytes(),
                "snapshot_seal_ms": seal_ms, "quality": quality, "traffic": logical_reads, "timing": latency,
                "matched_flash_timing": matched_flash,
                "graph_hot_speedup_vs_flash": matched_flash["graph_hot"]["median_us"] / latency["graph_hot"]["median_us"],
                "graph_flushed_speedup_vs_flash": matched_flash["graph_flushed"]["median_us"] / latency["graph_flushed"]["median_us"],
            }
            records.append(result)
            print(json.dumps({key: value for key, value in result.items() if key not in ("timing", "matched_flash_timing")}), flush=True)
    flash_after = timing(flash, flush, args.repeats, args.iterations)
    report = {
        "args": vars(args), "snapshot": data["args"], "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "calibration_token_sha256": cal["token_sha256"],
        "test_token_sha256": test["token_sha256"],
        "quality_queries": len(q), "timed_queries": 1,
        "flash_before": flash_before, "flash_after": flash_after, "records": records,
        "scope": "Single-layer frozen-prefix decode attention; not incremental serving or model throughput",
        "memory_scope": "Packed runtime cache only; encoding geometry, source snapshot and dense benchmark oracle excluded; workspace separate",
        "timing_scope": "All reader kernels included; preprocessing/sealing and graph capture excluded; flushed GPU timing excludes 128 MiB scrub",
        "bound_scope": "Local V approximation for fixed Q/K, with numerical test slack; not a global generation quality certificate",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
