"""Measure warmed QC7 prefill capacity without any decode steps."""

import os
from pathlib import Path
from time import perf_counter

import torch
from nanovllm import SamplingParams

from execution_bench import setup
from interleave import B, P
from portable_search import save
from snapshot import tokens_from_file


def main():
    root = Path(os.environ["OUT"])
    engine = setup("qc7", B, 2, root)
    ids = (
        tokens_from_file(
            Path(os.environ["DATA"]) / "wikitext-test.arrow", engine.tokenizer, B * 8193
        )
        .view(B, -1)[:, :P]
        .tolist()
    )
    records = {"1": [], "2": []}
    for i in range(4):
        for w in [1, 2] if i % 2 == 0 else [2, 1]:
            engine.scheduler.max_num_batched_tokens = w * 8192
            torch.cuda.synchronize()
            t = perf_counter()
            o = engine.generate(
                ids, SamplingParams(max_tokens=1, ignore_eos=True), use_tqdm=False
            )
            torch.cuda.synchronize()
            elapsed = perf_counter() - t
            assert len(o) == B
            records[str(w)].append(elapsed)
            save(root / "prefill.json", records)
            print(w, i, B * P / elapsed, flush=True)


if __name__ == "__main__":
    main()
