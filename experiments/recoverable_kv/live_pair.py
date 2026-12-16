"""Force identical tokens before scheduler postprocessing in both API schedules."""

import torch
from nanovllm import SamplingParams
from nanovllm.recoverable.interactive import Interactive

from live_bench import B, P, T, load
from portable_search import save
from unified_quality import compare


@torch.inference_mode()
def force(llm, ids):
    runner, scheduler = llm.model_runner, llm.scheduler
    sampler, post = runner.sampler, scheduler.postprocess
    scores = None
    lp = None
    seen = torch.zeros(len(ids), T, dtype=torch.bool)
    mapping = {}

    def collect(logits, temps):
        nonlocal lp
        lp = logits.float().log_softmax(-1).cpu()
        return torch.zeros(logits.size(0), device=logits.device, dtype=torch.long)

    def inject(seqs, tokens, prefill):
        nonlocal scores, lp
        rows = [mapping.setdefault(s.seq_id, len(mapping)) for s in seqs]
        steps = [s.num_completion_tokens for s in seqs]
        if scores is None:
            scores = torch.empty(len(ids), T, lp.size(1), dtype=torch.float32)
        assert not seen[rows, steps].any()
        scores[rows, steps] = lp
        lp = None
        seen[rows, steps] = True
        post(seqs, ids[rows, [P + s for s in steps]].tolist(), prefill)

    runner.sampler, scheduler.postprocess = collect, inject
    try:
        outputs = llm.generate(
            ids[:, :P].tolist(),
            SamplingParams(max_tokens=T, ignore_eos=True),
            use_tqdm=False,
        )
        assert seen.all() and [o["token_ids"] for o in outputs] == ids[:, P:].tolist()
    finally:
        runner.sampler, scheduler.postprocess = sampler, post
    return scores


def main():
    torch.set_num_threads(6)
    root, llm, ids, graphs = load()
    llm.model_runner.graphs[B] = graphs["lookup"]
    ref = force(llm, ids)
    llm.model_runner.graphs[B] = graphs["direct"]
    llm.interactive = Interactive(llm.model_runner)
    scores = force(llm, ids)
    result = compare(ref, scores, ids)
    save(root / "pair.json", result)
    print(result)


if __name__ == "__main__":
    main()
