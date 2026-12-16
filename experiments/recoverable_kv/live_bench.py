"""Paired QC7 full cohort through the standard LLM.generate API."""

import os
import sys
from pathlib import Path
from time import perf_counter

import torch
from nanovllm import LLM, SamplingParams
from nanovllm.utils.context import reset_context, set_context

from interleave import B, P, T
from interleave_report import metrics
from portable_search import save
from snapshot import tokens_from_file


@torch.no_grad()
def load():
    root = Path(os.environ["OUT"])
    torch.manual_seed(42)
    llm = LLM(os.environ["MODEL"], kv_policy="qc7", max_num_seqs=B)
    ids = (
        tokens_from_file(
            Path(os.environ["DATA"]) / "wikitext-test.arrow", llm.tokenizer, B * 8193
        )
        .view(B, -1)[:, : P + T]
        .cpu()
    )
    r = llm.model_runner
    g = r.graph_vars
    graphs = {"direct": r.graphs[B]}
    for layer in r.model.model.layers:
        w = layer.self_attn.attn.window
        w.reader.direct = False
        w.reader.linear = False
    set_context(False, context_lens=g["context_lens"])
    args = g["input_ids"], g["positions"]
    with torch.inference_mode():
        g["outputs"].copy_(r.model(*args))
    ref = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(ref):
        g["outputs"].copy_(r.model(*args))
    reset_context()
    graphs["lookup"] = ref
    return root, llm, ids, graphs


def trial(llm, ids):
    r = llm.model_runner
    fn = r.run
    traces = {}

    def timed(seqs, prefill):
        out = fn(seqs, prefill)
        now = (perf_counter() - start) * 1000
        for s in seqs:
            traces.setdefault(s.seq_id, []).append(now)
        return out

    r.run = timed
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    try:
        outputs = llm.generate(
            ids, SamplingParams(max_tokens=T, ignore_eos=True), use_tqdm=False
        )
        torch.cuda.synchronize()
        seconds = perf_counter() - start
    finally:
        r.run = fn
    assert len(outputs) == len(ids) and all(len(o["token_ids"]) == T for o in outputs)
    times = list(traces.values())
    return {
        "seconds": seconds,
        "times_ms": times,
        "peak": torch.cuda.max_memory_allocated(),
        "decode_ms": (times[-1][-1] - times[-1][0]) / (T - 1),
    }


def main():
    root, llm, ids, graphs = load()
    prompts = ids[:, :P].tolist()
    rows = {k: [] for k in graphs}
    if "profile" in sys.argv:
        trial(llm, prompts)
        with torch.cuda.profiler.profile():
            for key, graph in graphs.items():
                llm.model_runner.graphs[B] = graph
                with torch.cuda.nvtx.range(key):
                    trial(llm, prompts)
        return
    for i in range(4):
        for name in list(graphs) if i % 2 == 0 else list(reversed(graphs)):
            llm.model_runner.graphs[B] = graphs[name]
            torch.manual_seed(42 + i)
            r = trial(llm, prompts)
            rows[name].append(r)
            print(i, name, metrics(r)["tps"], r["decode_ms"], flush=True)
            save(root / "live.json", rows)


if __name__ == "__main__":
    main()
