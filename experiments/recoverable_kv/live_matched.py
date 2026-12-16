"""Matched B8 CUDA Graph API baseline and teacher-forced full-vocabulary KL."""

import os
import sys
from pathlib import Path

import torch
from nanovllm import LLM, SamplingParams

from interleave import P, T
from live_bench import trial
from portable_search import save
from snapshot import tokens_from_file
from unified_quality import compare


def force(llm, ids):
    runner = llm.model_runner
    run, sampler = runner.run, runner.sampler
    scores = None
    seen = torch.zeros(len(ids), T, dtype=torch.bool)
    indices = {}

    def intercept(seqs, prefill):
        rows = [indices.setdefault(s.seq_id, len(indices)) for s in seqs]
        steps = [s.num_completion_tokens for s in seqs]

        def collect(logits, temps):
            nonlocal scores
            if scores is None:
                scores = torch.empty(len(ids), T, logits.size(1), dtype=torch.float32)
            assert not seen[rows, steps].any()
            scores[rows, steps] = logits.float().log_softmax(-1).cpu()
            seen[rows, steps] = True
            return ids[rows, [P + s for s in steps]].cuda()

        runner.sampler = collect
        return run(seqs, prefill)

    runner.run = intercept
    try:
        out = llm.generate(
            ids[:, :P].tolist(),
            SamplingParams(max_tokens=T, ignore_eos=True),
            use_tqdm=False,
        )
        assert seen.all() and [s["token_ids"] for s in out] == ids[:, P:].tolist()
    finally:
        runner.run, runner.sampler = run, sampler
    return scores


def main():
    mode = sys.argv[1]
    root = Path(os.environ["OUT"])
    torch.set_num_threads(6)
    llm = LLM(
        os.environ["MODEL"],
        max_model_len=8192,
        max_num_seqs=8,
        exact_batch_cache=True,
        kv_policy=None if mode == "bf16" else "qc7",
    )
    ids = (
        tokens_from_file(
            Path(os.environ["DATA"]) / "wikitext-test.arrow", llm.tokenizer, 8 * 8193
        )
        .view(8, -1)[:, : P + T]
        .cpu()
    )
    prompts = ids[:, :P].tolist()
    rows = []
    for i in range(4):
        llm.scheduler.block_manager.hash_to_block_id.clear()
        torch.manual_seed(42 + i)
        row = trial(llm, prompts)
        print(i, mode, 1024 / row["seconds"], row["decode_ms"], flush=True)
        rows.append(row)
    llm.scheduler.block_manager.hash_to_block_id.clear()
    scores = force(llm, ids)
    path = root / "reference.pt"
    if mode == "bf16":
        torch.save(scores, path)
    quality = compare(
        torch.load(path, map_location="cpu", weights_only=True), scores, ids
    )
    print(quality, flush=True)
    save(root / f"{mode}.json", {"runs": rows, "quality": quality})


if __name__ == "__main__":
    main()
