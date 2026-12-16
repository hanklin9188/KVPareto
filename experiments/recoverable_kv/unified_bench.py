import os
import sys
from pathlib import Path

import torch

from execution_bench import setup
from interleave_report import metrics
from portable_search import read, save
from snapshot import tokens_from_file
from unified_engine import B, Unified
from unified_plan import make_policy


def load():
    root = Path(os.environ["OUT"])
    torch.manual_seed(42)
    engine = setup("qc7", B, 2, root)
    data = tokens_from_file(
        Path(os.environ["DATA"]) / "wikitext-test.arrow", engine.tokenizer, B * 8193
    ).view(B, -1)
    return root, Unified(engine), data


def main():
    root, u, data = load()
    names = sys.argv[1:]
    for i in range(4):
        for name in names[i % len(names) :] + names[: i % len(names)]:
            path = root / f"{name}.json"
            saved = read(path) if path.exists() else []
            if len(saved) > i:
                continue
            policy = make_policy(name, root)
            row = u.run(data, name, policy=policy)
            if policy:
                row["actions"] = policy.trace
            stats = metrics(row)
            print(
                name,
                i,
                *[
                    round(stats[k], 2)
                    for k in ["tps", "ttft95", "max_gap", "interactive_100", "peak_gib"]
                ],
                flush=True,
            )
            save(path, saved + [row])


if __name__ == "__main__":
    main()
