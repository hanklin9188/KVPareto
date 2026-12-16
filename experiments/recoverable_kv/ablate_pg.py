"""Compare saved full-width layouts on held-out PG-19 books."""

import hashlib
import json
import math
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from corpus_eval import configure


@torch.inference_mode()
def main():
    path, folder = sys.argv[1:3]
    folder = Path(folder)
    tok = AutoTokenizer.from_pretrained(path)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    books = pq.read_table(folder / "pg.parquet", columns=["text"])["text"]
    start, count = 24, 16
    docs = [
        tok.encode(book.as_py(), add_special_tokens=False, verbose=False)[:16385]
        for book in books[start : start + count]
    ]
    hashes = [
        hashlib.sha256(torch.tensor(d).numpy().tobytes()).hexdigest() for d in docs
    ]
    report = {"hashes": hashes, "counts": [len(d) - 1 for d in docs], "results": {}}
    for mode in ("dense", "adaptive", "compact", "projected"):
        configure(model, folder / mode, mode)
        losses = []
        for doc in docs:
            ids = torch.tensor(doc, device="cuda")
            h = model.model(ids[None, :-1], use_cache=False).last_hidden_state[0]
            blocks = [
                torch.nn.functional.cross_entropy(
                    model.lm_head(x).float(), y, reduction="sum"
                )
                for x, y in zip(h.split(512), ids[1:].split(512), strict=True)
            ]
            losses.append(torch.stack(blocks).cpu().tolist())
        ppl = math.exp(sum(map(sum, losses)) / sum(report["counts"]))
        report["results"][mode] = {"ppl": ppl, "nll_512": losses}
        print(mode, ppl, flush=True)
        (folder / "full_pg.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    main()
