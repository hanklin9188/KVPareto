"""Full-vocabulary teacher forcing and ordinary API rollover smoke checks."""

import torch
from nanovllm import SamplingParams

from interleave_quality import measure
from live_bench import B, load
from portable_search import save
from unified_quality import compare


def main():
    torch.set_num_threads(6)
    root, llm, ids, graphs = load()
    result = {}
    scheduler = llm.scheduler
    for name in ("lookup", "direct"):
        llm.model_runner.graphs[B] = graphs[name]
        s = measure(llm, ids, "serial")
        if name == "lookup":
            ref = s
        result[name] = compare(ref, s, ids)
        print(name, result[name], flush=True)
    llm.scheduler = scheduler
    prompts = [
        "Hello there",
        *[
            ([10 + i] * n)
            for i, n in enumerate((255, 511, 767, 1023, 1279, 1535, 1791, 2047))
        ],
    ]
    sp = [
        SamplingParams(max_tokens=5 + i % 3, ignore_eos=True)
        for i in range(len(prompts))
    ]
    # Exercise different completion times, page boundaries, and physical slot reuse.
    for _ in range(2):
        out = llm.generate(prompts, sp, use_tqdm=False)
        assert [len(o["token_ids"]) for o in out] == [p.max_tokens for p in sp]
        assert llm.is_finished()
        prompts.reverse()
    llm.add_request([14] * 511, SamplingParams(max_tokens=6, ignore_eos=True))
    llm.step()
    llm.add_request("What is a cache?", SamplingParams(max_tokens=3, ignore_eos=True))
    finished = []
    while not llm.is_finished():
        finished.extend(llm.step()[0])
    assert sorted(len(x[1]) for x in finished) == [3, 6]
    save(root / "quality.json", result)


if __name__ == "__main__":
    main()
