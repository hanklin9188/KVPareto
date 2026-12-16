"""Time interactive QC7 and exercise a mixed cohort through the public API."""

import os
from pathlib import Path
from time import perf_counter

import torch
from nanovllm import LLM, SamplingParams

from interleave import B, P, T
from interleave_report import metrics
from portable_search import save
from snapshot import tokens_from_file


def main():
    root = Path(os.environ["OUT"])
    llm = LLM(
        os.environ["MODEL"], kv_policy="qc7", kv_schedule="interactive", max_num_seqs=B
    )
    prompts = (
        tokens_from_file(
            Path(os.environ["DATA"]) / "wikitext-test.arrow", llm.tokenizer, B * 8193
        )
        .view(B, -1)[:, :P]
        .tolist()
    )
    sched = llm.scheduler
    post = sched.postprocess

    def timed(seqs, tokens, prefill):
        now = (perf_counter() - start) * 1000
        for s in seqs:
            times.setdefault(s.seq_id, []).append(now)
        post(seqs, tokens, prefill)

    sched.postprocess = timed
    rows = []
    for i in range(4):
        torch.manual_seed(42 + i)
        times = {}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        outputs = llm.generate(
            prompts, SamplingParams(max_tokens=T, ignore_eos=True), use_tqdm=False
        )
        torch.cuda.synchronize()
        row = {
            "times_ms": list(times.values()),
            "seconds": perf_counter() - start,
            "peak": torch.cuda.max_memory_allocated(),
        }
        assert len(outputs) == B and all(len(o["token_ids"]) == T for o in outputs)
        m = metrics(row)
        print(i, m["tps"], m["ttft95"], m["max_gap"], m["interactive_100"], flush=True)
        rows.append(row)
        save(root / "interactive.json", rows)
    sched.postprocess = post
    prompts = [
        [i + 1] * n
        for i, n in enumerate([1, 255, 511, 512, 1279, 4031, 4032, 4033, 8190] * 3)
    ]
    params = [
        SamplingParams(max_tokens=3 if len(p) > 8000 else 6, ignore_eos=True)
        for p in prompts
    ]
    out = llm.generate(prompts, params, use_tqdm=False)
    assert [len(o["token_ids"]) for o in out] == [s.max_tokens for s in params]
    print("mixed cohort passed", flush=True)


if __name__ == "__main__":
    main()
