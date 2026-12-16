"""Run each mode in its own process. Time the public generate API."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from nanovllm import LLM, SamplingParams
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.recoverable.stream import StreamWindow as target

from fused_layout import MODES as FUSED
from serving_modes import MODES, resolve
from snapshot import tokens_from_file

SELECTIVE = ("select1", "select3", "select6")
QC = ("qc", "qc_add")
PORTABLE = ("k8v4", "k8v8", "k4v8", "k4v4")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=MODES + SELECTIVE + FUSED + QC + PORTABLE)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--native-split", choices=("validation", "test", "confirm"))
    parser.add_argument("--portable-audit", action="store_true")
    args = parser.parse_args()
    if args.portable_audit and args.native_split != "test":
        parser.error("portable audit needs test split")
    if args.native_split and (not args.quality or args.length != 8192):
        parser.error("native split requires 8K quality mode")
    if args.quality and (args.batch != 4 or args.length not in (8192, 16384)):
        parser.error("quality needs batch 4 with 8K or 16K")
    b, n = args.batch, args.length
    if args.mode in PORTABLE:
        from transformers import AutoConfig

        count = AutoConfig.from_pretrained(args.model).num_hidden_layers
        folder, stream = args.out / args.mode, True
        folder.mkdir(exist_ok=True)
        spec = {
            "plan": [7] * count,
            "key_bits": [int(args.mode[1])] * count,
            "value_bits": [int(args.mode[3])] * count,
            "delay_pages": [0] * count,
        }
        (folder / "allocation.json").write_text(json.dumps(spec))
    elif args.mode in FUSED + QC:
        if (n, b) != (8192, 4):
            parser.error("Fused benchmark requires batch 4 at 8192")
        from fused_layout import install

        folder, stream = install(args.out, args.mode), True
    elif args.mode in SELECTIVE:
        if n != 8192 or b != 4:
            parser.error("Selective experiment requires batch 4 and length 8192")
        from selective_kernel import install

        install(args.out, args.mode)
        folder, stream = resolve(args.out, "compact")
    else:
        folder, stream = resolve(args.out, args.mode)
    torch.manual_seed(42)
    capture = []
    pack = []
    original = ModelRunner.capture_cudagraph

    def capture_graph(runner):
        torch.cuda.synchronize()
        t = perf_counter()
        original(runner)
        torch.cuda.synchronize()
        capture.append(perf_counter() - t)

    ModelRunner.capture_cudagraph = capture_graph
    prefill = target.prefill

    def record(window, k, v):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        prefill(window, k, v)
        end.record()
        pack.append((start, end))

    target.prefill = record
    t = perf_counter()
    engine = LLM(
        args.model,
        max_num_seqs=b,
        max_model_len=n,
        max_num_batched_tokens=b * n,
        metric_cache=str(folder) if args.mode != "dense" else None,
        metric_stream=stream,
    )
    torch.cuda.synchronize()
    init = perf_counter() - t
    skip = 167000 if n == 16384 else 116000 + 8193
    split = "validation" if args.native_split == "validation" else "test"
    if args.native_split:
        offsets = {"validation": (12, 16), "test": (0, 4), "confirm": (8, 20)}[
            args.native_split
        ]
        if args.portable_audit:
            offsets = (0, 4, 8, 20)
        skip = offsets[0] * (n + 1)
    ids = tokens_from_file(
        args.data / f"wikitext-{split}.arrow",
        engine.tokenizer,
        skip + b * (n + 1),
    )[skip:].view(b, n + 1)
    prompts = ids[:, : n - 128].tolist()
    sp = SamplingParams(max_tokens=128, ignore_eos=True, temperature=0.7)
    step = engine.step
    times = []

    def timed():
        result = step()
        times.append(perf_counter())
        return result

    engine.step = timed
    samples = []
    # Disable prefix hits even on the dense control.
    for j in range(4):
        engine.scheduler.block_manager.hash_to_block_id.clear()
        times.clear()
        pack.clear()
        torch.cuda.synchronize()
        t = perf_counter()
        result = engine.generate(prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        elapsed = perf_counter() - t
        assert len(result) == b and all(len(x["token_ids"]) == 128 for x in result)
        assert len(times) == 128
        row = {
            "prefill_s": times[0] - t,
            "pack_ms": sum(a.elapsed_time(z) for a, z in pack),
            "p95_ms": sorted(1000 * (b1 - a1) for a1, b1 in itertools.pairwise(times))[
                120
            ],
            "tpot_ms": 1000 * (times[-1] - times[0]) / 127,
            "decode_tps": b * 127 / (times[-1] - times[0]),
            "total_s": elapsed,
            "tps": b * 128 / elapsed,
        }
        print(args.mode, j, row, flush=True)
        samples.append(row)
    workspace = 0
    kv = 0
    for m in engine.model_runner.model.modules():
        if not hasattr(m, "window"):
            continue
        if m.window is None:
            kv += b * n * m.num_kv_heads * m.head_dim * 4
        else:
            r = m.window.reader
            workspace += r.workspace_bytes()
            kv += r.cache.memory()["persistent_cache_bytes"]
    report = {
        "kv_bytes": kv,
        "reader_workspace_bytes": workspace,
        "peak_allocated": torch.cuda.max_memory_allocated(),
        "mode": args.mode,
        "batch": b,
        "length": n,
        "init_s": init,
        "capture_s": capture[0],
        "samples": samples,
        "median": {k: median(s[k] for s in samples[1:]) for k in samples[0]},
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
    }
    (args.out / f"serving_{n}_{b}_{args.mode}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    if args.quality:
        from serve_quality import measure_quality

        engine.scheduler.block_manager.hash_to_block_id.clear()
        engine.step = step
        if args.native_split:
            from copy import copy

            for j in range(len(offsets)):
                run = copy(args)
                run.out = args.out / f"block{j}"
                run.out.mkdir(exist_ok=True)
                engine.scheduler.block_manager.hash_to_block_id.clear()
                measure_quality(run, engine, split, offsets[j] * (n + 1))
        else:
            measure_quality(args, engine)
    if args.portable_audit:
        from portable_probe import measure

        measure(args, engine)


if __name__ == "__main__":
    main()
