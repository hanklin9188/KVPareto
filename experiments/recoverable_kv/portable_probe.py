"""Native five-way paragraph matching with the answer scored on a decode replay."""

import hashlib
import json
import os
import random
import re
import zipfile
from pathlib import Path

import torch
from nanovllm import SamplingParams


def examples(tokenizer):
    archive = Path(os.environ.get("LONG_DIR", "../../artifacts/mixed")) / "long.zip"
    with zipfile.ZipFile(archive) as z:
        lines = z.read("data/passage_retrieval_en.jsonl").splitlines()
    # Use the same candidate identities for all tokenizers. No score-based filtering.
    for i, line in enumerate(lines[:80]):
        d = json.loads(line)
        paragraphs = re.split(r"Paragraph \d+: ", d["context"])[1:]
        gold = int(d["answers"][0].split()[-1]) - 1
        rng = random.Random(910 + i)
        choices = rng.sample([j for j in range(len(paragraphs)) if j != gold], 4)
        position = rng.randrange(5)
        choices.insert(position, gold)

        def encode(text):
            return tokenizer.encode(text, add_special_tokens=False)

        ids = encode("Read five paragraphs. Choose the one described by the summary.\n")
        for j, key in enumerate(choices, 1):
            ids += encode(f"\nParagraph {j}: ") + encode(paragraphs[key])[:1000]
        ids += (
            encode("\nSummary: ")
            + encode(d["input"])[:512]
            + encode(
                "\nWhich paragraph matches the summary? Answer with the number.\nParagraph "
            )
        )
        assert 0 < len(ids) < 8192
        yield i, ids, position + 1


@torch.inference_mode()
def measure(args, llm, source=examples, prefix="probe"):
    tok = llm.tokenizer
    rows = list(source(tok))
    digits = [tok.encode(str(i), add_special_tokens=False) for i in range(1, 6)]
    assert all(len(d) == 1 for d in digits)
    labels = torch.tensor([d[0] for d in digits], device="cuda")
    records = []
    for start in range(0, len(rows), 4):
        batch = rows[start : start + 4]
        last = torch.tensor([ids[-1] for _, ids, _ in batch], device="cuda")
        steps = []

        def force(logits, temperatures, steps=steps, batch=batch, last=last):
            steps.append(len(logits))
            assert len(logits) == len(batch)
            if len(steps) == 1:
                return last
            return labels[logits.index_select(1, labels).argmax(-1)]

        llm.model_runner.sampler = force
        llm.scheduler.block_manager.hash_to_block_id.clear()
        out = llm.generate(
            [ids[:-1] for _, ids, _ in batch],
            SamplingParams(max_tokens=2, ignore_eos=True),
            use_tqdm=False,
        )
        assert len(steps) == 2
        for (idx, ids, gold), o in zip(batch, out, strict=True):
            assert o["token_ids"][0] == ids[-1]
            records.append(
                {
                    "index": idx,
                    "hash": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                    "length": len(ids),
                    "gold": gold,
                    "answer": int(tok.decode(o["token_ids"][1:])),
                }
            )
    (args.out / f"{prefix}_{args.mode}.json").write_text(
        json.dumps(records, indent=2) + "\n"
    )
