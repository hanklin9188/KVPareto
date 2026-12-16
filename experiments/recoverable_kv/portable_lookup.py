"""Supplement paragraph matching with balanced, single-token key retrieval."""

import argparse
import random
from pathlib import Path

from nanovllm import LLM

from portable_probe import measure


def examples(tok):
    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    intro = encode(
        "Memorize the number assigned to each item. Repeat the exact value when asked.\n"
    )
    for i in range(80):
        rng = random.Random(2093 + i)
        keys = rng.sample(range(10000, 99999), 300)
        target = 30 + 60 * ((i // 5) % 4)
        answer = 1 + i % 5
        lines = [
            f"Item {key} has number {answer if j == target else rng.randrange(1, 6)}.\n"
            for j, key in enumerate(keys)
        ]
        ids = (
            intro
            + encode("".join(lines))
            + encode(
                f"\nLook up the number for item {keys[target]}.\nItem {keys[target]} has number "
            )
        )
        assert (
            1024 < len(ids) < 8192 and len(encode("".join(lines[target + 1 :]))) > 256
        )
        yield i, ids, answer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("mode")
    args = p.parse_args()
    compressed = args.mode != "dense"
    engine = LLM(
        args.model,
        max_num_seqs=4,
        max_model_len=8192,
        max_num_batched_tokens=32768,
        metric_cache=str(args.out / args.mode) if compressed else None,
        metric_stream=compressed,
    )
    measure(args, engine, examples, "lookup")


if __name__ == "__main__":
    main()
