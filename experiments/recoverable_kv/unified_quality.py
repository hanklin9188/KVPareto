"""Teacher-force every position against the original two-prompt QC7 engine."""

import os
import sys
from pathlib import Path

import torch

from execution_bench import setup
from interleave_quality import measure
from portable_search import read, save
from snapshot import tokens_from_file
from unified_engine import B, P, T, Unified
from unified_plan import Replay


def compare(ref, s, ids):
    kl = []
    for a, b in zip(ref, s, strict=True):
        a, b = a.double(), b.double()
        kl.append((a.exp() * (a - b)).sum(-1))
    kl = torch.stack(kl)
    return {
        "ppl": float((-s.gather(2, ids[:, P:, None]).mean()).exp()),
        "kl": kl.mean().item(),
        "max_kl": kl.max().item(),
        "agreement": float((ref.argmax(-1) == s.argmax(-1)).double().mean()),
        "exact": torch.equal(ref, s),
    }


@torch.inference_mode()
def main():
    root = Path(os.environ["OUT"])
    torch.set_num_threads(6)
    engine = setup("qc7", B, 2, root)
    ids = (
        tokens_from_file(
            Path(os.environ["DATA"]) / "wikitext-test.arrow", engine.tokenizer, B * 8193
        )
        .view(B, -1)[:, : P + T]
        .cpu()
    )
    ref = measure(engine, ids, "serial")
    u = Unified(engine)
    path = root / "unified_quality.json"
    results = read(path) if path.exists() else {}
    results["qc7"] = compare(ref, ref, ids)
    print(results["qc7"], flush=True)
    s = torch.empty_like(ref)
    for name in sys.argv[1:]:
        if name in results:
            continue
        plans = [None]
        if name.startswith("adaptive") or name == "balanced":
            plans = [row["actions"] for row in read(root / f"{name}.json")[1:]]
        scores = []
        for actions in plans:
            seen = torch.zeros(B, T, dtype=torch.bool)

            def collect(slots, steps, lp, seen=seen):
                assert not seen[slots, steps].any()
                s[slots, steps] = lp
                seen[slots, steps] = True

            u.run(ids, name, collect, Replay(actions) if actions else None)
            assert seen.all() and u.outputs == ids[:, P:].tolist()
            scores.append(compare(ref, s, ids))
        results[name] = scores
        print(name, scores, flush=True)
        save(path, results)


if __name__ == "__main__":
    main()
