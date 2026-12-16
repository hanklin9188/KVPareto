"""Run one arm per process, with common replay width and cold prompt caches."""

import os
import sys
from pathlib import Path
from time import perf_counter

import torch
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler

from interleave_report import metrics
from live_pair import P, T, force
from portable_search import save
from snapshot import tokens_from_file
from unified_quality import compare

B = 8


def run(name):
    root = Path(os.environ["OUT"])
    torch.set_num_threads(6)
    torch.manual_seed(42)
    packed = name.startswith("qc7")
    scheduled = name != "bf16"
    llm = LLM(
        os.environ["MODEL"],
        max_model_len=8192,
        max_num_seqs=B,
        exact_batch_cache=True,
        kv_policy="qc7" if packed else None,
        kv_schedule="interactive" if scheduled else "offline",
        kv_early_exit=name == "qc7_exit",
    )
    runner = llm.model_runner
    assert B in runner.graphs
    runner.graph_bs = [B]
    ids = (
        tokens_from_file(
            Path(os.environ["DATA"]) / "wikitext-test.arrow", llm.tokenizer, B * 8193
        )
        .view(B, -1)[:, : P + T]
        .cpu()
    )
    prompts = ids[:, :P].tolist()

    def trial(seed):
        torch.manual_seed(seed)
        llm.scheduler = Scheduler(runner.config)
        post = llm.scheduler.postprocess
        times = {}

        def timed(seqs, tokens, prefill):
            now = (perf_counter() - start) * 1000
            for s in seqs:
                times.setdefault(s.seq_id, []).append(now)
            post(seqs, tokens, prefill)

        llm.scheduler.postprocess = timed
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        out = llm.generate(
            prompts, SamplingParams(max_tokens=T, ignore_eos=True), use_tqdm=False
        )
        torch.cuda.synchronize()
        row = {
            "seed": seed,
            "seconds": perf_counter() - start,
            "peak": torch.cuda.max_memory_allocated(),
            "times_ms": list(times.values()),
        }
        llm.scheduler.postprocess = post
        assert len(out) == B and all(len(x["token_ids"]) == T for x in out)
        m = metrics(row, B)
        print(name, seed, m["tps"], m["ttft95"], m["max_gap"], flush=True)
        return row

    trials = [trial(seed) for seed in range(42, 46)]
    llm.scheduler = Scheduler(runner.config)
    scores = force(llm, ids)
    if name in ("bf16", "qc7_layer"):
        torch.save(scores, root / f"{name}.pt")

    def load(arm):
        return torch.load(root / f"{arm}.pt", weights_only=True, map_location="cpu")

    quality = compare(load("bf16"), scores, ids)
    if name == "qc7_exit":
        quality["exact_vs_qc7_layer"] = torch.equal(load("qc7_layer"), scores)
    print(name, quality, flush=True)
    if scheduled:
        mixed = [
            [i + 1] * n
            for i, n in enumerate(
                [1, 255, 511, 512, 1279, 4031, 4032, 4033, 8190, 257, 8064]
            )
        ]
        params = [
            SamplingParams(max_tokens=3 if len(p) > 8100 else 6, ignore_eos=True)
            for p in mixed
        ]
        out = llm.generate(mixed, params, use_tqdm=False)
        assert [len(x["token_ids"]) for x in out] == [x.max_tokens for x in params]
    save(
        root / f"{name}.json",
        {
            "arm": name,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "trials": trials,
            "quality": quality,
        },
    )


if __name__ == "__main__":
    run(sys.argv[1])
