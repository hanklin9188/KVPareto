"""Matched LongBench subset and hidden six-digit code retrieval via native graph replay."""

import hashlib
import json
import random
import re
import string
import sys
import zipfile
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch

from nanovllm import LLM, SamplingParams


def words(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", s).split()


def f1(pred, answer):
    a, b = words(pred), words(answer)
    n = sum((Counter(a) & Counter(b)).values())
    return 2 * n / (len(a) + len(b)) if n else 0.0


def cases(folder, tok):
    def prompt(text):
        return tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    with zipfile.ZipFile(folder / "long.zip") as archive:
        for task in ("hotpotqa", "multifieldqa_en", "passage_retrieval_en"):
            count = 0
            for j, line in enumerate(archive.read(f"data/{task}.jsonl").splitlines()):
                d = json.loads(line)
                if task == "passage_retrieval_en":
                    text = (
                        "Read the numbered paragraphs and identify which paragraph matches the summary.\n"
                        + d["context"]
                        + "\nSummary: "
                        + d["input"]
                        + "\nReply only with Paragraph followed by its number."
                    )
                else:
                    text = (
                        "Answer the question using only the passages. Give just the short answer without an explanation.\n"
                        + d["context"]
                        + "\nQuestion: "
                        + d["input"]
                        + "\nAnswer:"
                    )
                ids = prompt(text)
                if not 600 <= len(ids) <= 16352:
                    continue
                yield task, j, ids, d["answers"], None
                count += 1
                if count == 24:
                    break
    books = pq.read_table(folder / "pg.parquet", columns=["text"])["text"]
    rng = random.Random(20261216)
    for seed in range(3):
        hay = tok.encode(books[8 + seed].as_py()[:140000], add_special_tokens=False)
        for n in (2048, 8192, 16352):
            for depth in (10, 30, 50, 70, 90):
                code = str(rng.randrange(100000, 1000000))
                needle = tok.encode(
                    "\nThe secret code for the blue lighthouse is " + code + ".\n",
                    add_special_tokens=False,
                )
                template = prompt(
                    "Read this text carefully.\n<|endoftext|>\nWhat is the secret code for the blue lighthouse? Return only the six digits."
                )
                j = template.index(tok.convert_tokens_to_ids("<|endoftext|>"))
                length = n - len(template) + 1 - len(needle)
                cut = length * depth // 100
                ids = (
                    template[:j]
                    + hay[:cut]
                    + needle
                    + hay[cut:length]
                    + template[j + 1 :]
                )
                assert len(ids) == n
                yield "needle", seed, ids, [code], depth


def main():
    model, folder, mode = sys.argv[1:4]
    passage_only = sys.argv[4:] == ["--passage-only"]
    if sys.argv[4:] and not passage_only:
        raise ValueError("Expected --passage-only")
    folder = Path(folder)
    path = folder / ("checkpoint" if mode == "mixed" else mode)
    llm = LLM(
        model,
        max_model_len=16384,
        max_num_seqs=1,
        max_num_batched_tokens=16384,
        metric_cache=None if mode == "dense" else str(path),
        metric_stream=mode != "dense",
    )
    tok = llm.tokenizer
    records = {}
    for task, j, ids, answers, depth in cases(folder, tok):
        if passage_only and task != "passage_retrieval_en":
            continue
        # Force final prompt tokens via the decode path to exercise compressed history.
        suffix = torch.tensor(ids[-16:], device="cuda")
        step = 0

        def sample(logits, temperatures, suffix=suffix):
            nonlocal step
            step += 1
            return suffix[step - 1 : step] if step <= 16 else logits.argmax(-1)

        llm.model_runner.sampler = sample
        llm.scheduler.block_manager.hash_to_block_id.clear()
        result = llm.generate(
            [ids[:-16]], SamplingParams(max_tokens=48, ignore_eos=True), use_tqdm=False
        )[0]["token_ids"]
        assert result[:16] == ids[-16:]
        tokens = result[16:]
        if tok.eos_token_id in tokens:
            tokens = tokens[: tokens.index(tok.eos_token_id)]
        pred = tok.decode(tokens, skip_special_tokens=True).strip().split("\n")[0]
        if task == "needle":
            score = float(pred == answers[0])
        elif task == "passage_retrieval_en":
            numbers = re.findall(r"\d+", pred)
            score = (
                numbers.count(re.search(r"\d+", answers[0]).group()) / len(numbers)
                if numbers
                else 0.0
            )
        else:
            score = max(f1(pred, a) for a in answers)
        rows = records.setdefault(task, [])
        rows.append(
            {
                "index": j,
                "length": len(ids),
                "depth": depth,
                "score": score,
                "hash": hashlib.sha256(str(ids).encode()).hexdigest(),
            }
        )
        if len(rows) % 8 == 0:
            print(
                task, len(rows), sum(r["score"] for r in rows) / len(rows), flush=True
            )
        prefix = "passage" if passage_only else "long"
        (folder / f"{prefix}_{mode}.json").write_text(json.dumps(records, indent=2))
        if passage_only and len(rows) == 24:
            break
    assert list(map(len, records.values())) == (
        [24] if passage_only else [24, 24, 24, 45]
    )


if __name__ == "__main__":
    main()
