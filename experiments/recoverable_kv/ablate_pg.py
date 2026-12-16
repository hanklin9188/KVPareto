"""Teacher-forced V representation ablation. No serving kernel changes."""

import hashlib
import json
import math
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from corpus_eval import configure, encode, quant
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).parent / "results" / "mixed"


def direct(k, v, g, r, kb, vb):
    # One symmetric scale per token and KV head across all 128 value channels.
    return quant(k, kb), quant(v.transpose(-1, -2), vb).transpose(-1, -2)


def select(model, mode):
    config = "dense" if mode == "dense" else "mixed" if mode == "direct4_k" else "vonly"
    configure(model, ROOT / "checkpoint", config)
    for i, layer in enumerate(model.model.layers):
        a = layer.self_attn
        a.delay_pages = 3 if mode == "recent" else 0
        a.codec_fn = direct if mode.startswith("direct") else encode
        if mode == f"restore_{i}":
            a.codec = None
        if a.codec:
            g, r, kb, vb = a.codec
            assert r == 64
            vb = {"rank_only": 16, "rank8": 8, "direct4": 4, "direct4_k": 4}.get(
                mode, vb
            )
            a.codec = g, r, kb, vb


@torch.inference_mode()
def main():
    path, folder = sys.argv[1:3]
    experiment = sys.argv[3] if len(sys.argv) > 3 else "ablate"
    assert experiment in ("ablate", "restore", "heldout", "full", "head")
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
    start = {"heldout": 16, "full": 24, "head": 40}.get(experiment, 0)
    count = {"head": 60, "full": 16}.get(experiment, 8)
    docs = [
        tok.encode(book.as_py(), add_special_tokens=False, verbose=False)[:16385]
        for book in books[start : start + count]
    ]
    hashes = [
        hashlib.sha256(torch.tensor(d).numpy().tobytes()).hexdigest() for d in docs
    ]
    if not start:
        assert (
            hashes
            == json.loads((ROOT / "ppl_dense.json").read_text())["pg19"]["hashes"]
        )
    report = {"hashes": hashes, "counts": [len(d) - 1 for d in docs], "results": {}}
    modes = {
        "ablate": (
            "dense",
            "vonly",
            "rank_only",
            "rank8",
            "direct4",
            "direct4_k",
            "recent",
        ),
        "restore": [
            f"restore_{i}"
            for i, opt in enumerate(
                json.loads((ROOT / "checkpoint/allocation.json").read_text())["plan"]
            )
            if opt
        ],
        "head": ["compact", "nohead"],
        "full": ["dense", "adaptive", "compact", "projected", "metric_full"],
        "heldout": ["dense", "vonly", "direct4", "direct4_k", "recent"],
    }[experiment]
    for mode in modes:
        if experiment in ("full", "head"):
            configure(model, folder / mode, mode)
        else:
            select(model, mode)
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
        if not start and mode in ("dense", "vonly"):
            ref = json.loads((ROOT / f"ppl_{mode}.json").read_text())["pg19"]
            assert math.isclose(ppl, ref["ppl"], rel_tol=1e-5)
        report["results"][mode] = {"ppl": ppl, "nll_512": losses}
        print(mode, ppl, flush=True)
        (folder / f"{experiment}_pg.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    main()
