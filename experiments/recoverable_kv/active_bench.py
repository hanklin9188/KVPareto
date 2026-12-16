import os
import sys
from pathlib import Path

import torch

from active_graph import MODES, Active
from execution_bench import setup
from interleave_report import metrics
from portable_search import read, save
from snapshot import tokens_from_file
from unified_engine import B, P, T


def load():
    root = Path(os.environ["OUT"])
    torch.manual_seed(42)
    engine = setup("qc7", B, 2, root)
    ids = tokens_from_file(
        Path(os.environ["DATA"]) / "wikitext-test.arrow", engine.tokenizer, B * 8193
    ).view(B, -1)[:, : P + T]
    return root, engine, ids


@torch.inference_mode()
def prepare_one(u, data):
    u.mode = "fixed"
    u.run(data, "tile")
    # Replay one token at the same valid position in the mutable last page.
    g = u.g
    u.slots.copy_(torch.arange(B, device="cuda"))
    g["input_ids"].copy_(data[:, P])
    g["positions"].fill_(P)
    g["context_lens"].zero_()
    g["context_lens"][0] = P + 1


@torch.inference_mode()
def micro(u, data, root):
    prepare_one(u, data)
    variants = list(u.bank)
    result = {f"{mode}_{b}": [] for mode, b in variants}
    for i in range(6):
        for mode, b in variants[i:] + variants[:i]:
            graph = u.bank[mode, b]
            graph.replay()
            a, z = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(5):
                graph.replay()
            z.record()
            z.synchronize()
            result[f"{mode}_{b}"].append(a.elapsed_time(z) / 5)
    save(root / "one.json", result)
    print(result, flush=True)


def main():
    root, engine, ids = load()
    u = Active(engine)
    print(u.capture, flush=True)
    if not (root / "one.json").exists():
        save(root / "capture.json", u.capture)
        micro(u, ids, root)
    names = sys.argv[1:] or [
        f"{mode}_{plan}" for plan in ("tile", "split") for mode in MODES
    ]
    for i in range(4):
        for name in names[i:] + names[:i]:
            path = root / f"{name}.json"
            rows = read(path) if path.exists() else []
            if len(rows) > i:
                continue
            u.mode, plan = name.split("_")
            r = u.run(ids, plan)
            m = metrics(r)
            print(
                name,
                i,
                *[
                    round(m[k], 3)
                    for k in ("tps", "ttft95", "max_gap", "interactive_100", "peak_gib")
                ],
                flush=True,
            )
            save(path, rows + [r])


if __name__ == "__main__":
    main()
