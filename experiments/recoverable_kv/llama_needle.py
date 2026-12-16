"""Native 8K retrieval check. Force only the space after the answer prefix."""

import json
import os
import random
import sys
from pathlib import Path

from nanovllm import SamplingParams
from nanovllm.engine.scheduler import Scheduler

from scale_run import Nano


def main():
    arm = sys.argv[1]
    root = Path(os.environ["OUT"])
    ids = json.loads((root / "llama.ids").read_text())
    engine = Nano(os.environ["LARGE"], arm).e
    tok = engine.tokenizer

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    (space,) = encode(" ")
    engine.scheduler = Scheduler(engine.model_runner.config)
    post = engine.scheduler.postprocess

    def inject(seqs, tokens, prefill):
        post(seqs, [space] * len(tokens) if prefill else tokens, prefill)

    engine.scheduler.postprocess = inject
    rng = random.Random(721)
    prompts = []
    records = []
    for i in range(24):
        gold = str(rng.randrange(100, 1000))
        assert len(encode(gold)) == 1
        depth = (512, 2560, 4608, 6912)[i % 4]
        key = encode(
            f"\nThe special magic number for the blue lighthouse is {gold}. Remember this number.\n"
        )
        end = encode(
            "\nWhat is the special magic number for the blue lighthouse?\nThe special magic number for the blue lighthouse is"
        )
        start = i * 1280
        background = ids[start : start + 8064 - len(key) - len(end)]
        prompt = background[:depth] + key + background[depth:] + end
        assert len(prompt) == 8064
        prompts.append(prompt)
        records.append({"depth": depth, "gold": gold})
    outputs = engine.generate(
        prompts, SamplingParams(max_tokens=2, ignore_eos=True), use_tqdm=False
    )
    for record, out in zip(records, outputs, strict=True):
        assert out["token_ids"][0] == space
        record["answer"] = tok.decode(out["token_ids"][1:]).strip()
    (root / f"needle_{arm}.json").write_text(json.dumps(records, indent=2) + "\n")
    print(arm, sum(x["answer"] == x["gold"] for x in records), flush=True)


if __name__ == "__main__":
    main()
