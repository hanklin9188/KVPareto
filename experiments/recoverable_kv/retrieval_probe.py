"""Paired paragraph retrieval with an enforced format and free answer digits."""

import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import torch

CAL = range(24, 40)
TEST = range(40, 104)


def probes(folder, tok, indices):
    with zipfile.ZipFile(folder / "long.zip") as f:
        lines = f.read("data/passage_retrieval_en.jsonl").splitlines()
    for index in indices:
        d = json.loads(lines[index])
        text = (
            "Read the numbered paragraphs and identify which paragraph matches the summary.\n"
            + d["context"]
            + "\nSummary: "
            + d["input"]
            + "\nReply only with Paragraph followed by its number."
        )
        ids = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids += tok.encode("Paragraph ", add_special_tokens=False)
        if 1536 <= len(ids) <= 16368:
            yield index, ids, int(d["answers"][0].split()[-1])


def digit_ids(tok):
    tokens = [tok.encode(str(d), add_special_tokens=False) for d in range(10)]
    assert all(len(t) == 1 for t in tokens)
    return [t[0] for t in tokens]


def evaluate(llm, ids, target, digits):
    # Only the last input token uses decode. The prompt K/V otherwise comes from dense prefill.
    from nanovllm import SamplingParams

    logits = []

    def sample(x, temperatures):
        if not logits:
            logits.append(None)
            return torch.tensor([ids[-1]], device=x.device)
        if len(logits) == 1:
            logits.append(x[0, digits].float().clone())
        return x.argmax(-1)

    llm.model_runner.sampler = sample
    llm.scheduler.block_manager.hash_to_block_id.clear()
    out = llm.generate(
        [ids[:-1]], SamplingParams(max_tokens=6, ignore_eos=True), use_tqdm=False
    )[0]["token_ids"]
    assert out[0] == ids[-1]
    tokens = out[1:]
    if llm.tokenizer.eos_token_id in tokens:
        tokens = tokens[: tokens.index(llm.tokenizer.eos_token_id)]
    answer = re.match(r"\s*([0-9]+)", llm.tokenizer.decode(tokens))
    pred = int(answer[1]) if answer else None
    return {
        "hash": hashlib.sha256(str(ids).encode()).hexdigest(),
        "length": len(ids),
        "gold": target,
        "answer": pred,
        "hit": pred == target,
        "digits": logits[1].tolist(),
    }


def main():
    from nanovllm import LLM

    model, root, mode = sys.argv[1:4]
    head = sys.argv[4:] == ["--head"]
    if sys.argv[4:] and not head:
        raise ValueError("Expected --head")
    test = range(104, 200) if head else TEST
    prefix = "head" if head else "retrieval"
    root = Path(root)
    llm = LLM(
        model,
        max_model_len=16384,
        max_num_seqs=1,
        max_num_batched_tokens=16384,
        metric_cache=None if mode == "dense" else str(root / mode),
        metric_stream=mode != "dense",
    )
    digits = digit_ids(llm.tokenizer)
    records = []
    for index, ids, target in probes(root, llm.tokenizer, test):
        records.append({"index": index, **evaluate(llm, ids, target, digits)})
        if len(records) % 8 == 0:
            print(mode, len(records), sum(x["hit"] for x in records), flush=True)
    (root / f"{prefix}_{mode}.json").write_text(
        json.dumps(records, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
