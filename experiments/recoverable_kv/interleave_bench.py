import os
import sys
from pathlib import Path
from time import perf_counter

import torch
from nanovllm import SamplingParams

from execution_bench import setup
from interleave import PLANS, B, Interleaved, P, T
from portable_search import read, save
from snapshot import tokens_from_file


def run(engine, name, ids):
    engine.scheduler = Interleaved(engine.metric_config, name)
    runner = engine.model_runner
    old = runner.run
    events = []

    def timed(seqs, prefill):
        out = old(seqs, prefill)
        now = perf_counter()
        if not prefill or seqs[0].num_cached_tokens + seqs[0].num_scheduled_tokens == P:
            events.append((now, [s.seq_id for s in seqs]))
        return out

    runner.run = timed
    try:
        torch.cuda.synchronize()
        start = perf_counter()
        result = engine.generate(
            ids, SamplingParams(max_tokens=T, ignore_eos=True), use_tqdm=False
        )
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
    finally:
        runner.run = old
    assert len(result) == B and all(len(x["token_ids"]) == T for x in result)
    traces = {}
    for t, seqs in events:
        for i in seqs:
            traces.setdefault(i, []).append((t - start) * 1000)
    assert len(traces) == B and all(len(a) == T for a in traces.values())
    return {
        "seconds": elapsed,
        "times_ms": [traces[i] for i in sorted(traces)],
        "peak": torch.cuda.max_memory_allocated(),
    }


def main():
    names = sys.argv[1:] or list(PLANS)
    root = Path(os.environ["OUT"])
    torch.manual_seed(42)
    engine = setup("qc7", B, 2, root)
    ids = (
        tokens_from_file(
            Path(os.environ["DATA"]) / "wikitext-test.arrow", engine.tokenizer, B * 8193
        )
        .view(B, -1)[:, :P]
        .tolist()
    )
    if any(PLANS[n][2] < P for n in names):
        from interleave_chunk import install

        install(engine)
    for i in range(4):
        for name in names[i % len(names) :] + names[: i % len(names)]:
            path = root / f"{name}.json"
            runs = read(path) if path.exists() else []
            if len(runs) > i:
                continue
            torch.cuda.reset_peak_memory_stats()
            r = run(engine, name, ids)
            print(
                name,
                i,
                round(B * T / r["seconds"], 1),
                round(max(t[1] - t[0] for t in r["times_ms"])),
                flush=True,
            )
            save(path, runs + [r])


if __name__ == "__main__":
    main()
