"""Run each mode in its own process. Time the public generate API."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from snapshot import tokens_from_file

from nanovllm import LLM, SamplingParams
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.recoverable.serving import Window


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=["dense", "gradient", "kl", "kl_mma"])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--length", type=int, default=8192)
    args = parser.parse_args()
    b, n = args.batch, args.length
    folder = args.out.parent / "unified" if args.mode == "gradient" else args.out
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
    prefill = Window.prefill

    def record(window, k, v):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        prefill(window, k, v)
        end.record()
        pack.append((start, end))

    Window.prefill = record
    t = perf_counter()
    engine = LLM(
        args.model,
        max_num_seqs=b,
        max_model_len=n,
        max_num_batched_tokens=b * n,
        metric_cache=str(folder) if args.mode != "dense" else None,
        metric_mma=args.mode == "kl_mma",
    )
    torch.cuda.synchronize()
    init = perf_counter() - t
    skip = 167000 if n == 16384 else 116000 + 8193
    ids = tokens_from_file(
        args.data / "wikitext-test.arrow", engine.tokenizer, skip + b * (n + 1)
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
            "decode_tps": b * 127 / (times[-1] - times[0]),
            "total_s": elapsed,
            "tps": b * 128 / elapsed,
        }
        print(args.mode, j, row, flush=True)
        samples.append(row)
    report = {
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


if __name__ == "__main__":
    main()
