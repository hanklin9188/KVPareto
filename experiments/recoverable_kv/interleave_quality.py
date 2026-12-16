"""Separate forced-token check of all 3,072 positions versus serialized QC7."""

import os
import sys
from pathlib import Path

import torch
from nanovllm import SamplingParams

from execution_bench import setup
from interleave import PLANS, B, Interleaved, P, T
from interleave_chunk import install
from portable_search import save
from snapshot import tokens_from_file


@torch.inference_mode()
def measure(engine, ids, name):
    engine.scheduler = Interleaved(engine.metric_config, name)
    r = engine.model_runner
    original = r.run
    sampler = r.sampler
    ids_by_seq = {}
    scores = None
    seen = torch.zeros(B, T, dtype=torch.bool)

    def call(seqs, prefill):
        nonlocal scores
        rows = [ids_by_seq.setdefault(s.seq_id, len(ids_by_seq)) for s in seqs]
        steps = [s.num_completion_tokens for s in seqs]
        final = (
            not prefill or seqs[0].num_cached_tokens + seqs[0].num_scheduled_tokens == P
        )

        def force(logits, temps):
            nonlocal scores
            if final:
                if scores is None:
                    scores = torch.empty(B, T, logits.size(1), dtype=torch.float32)
                assert not seen[rows, steps].any()
                scores[rows, steps] = logits.float().log_softmax(-1).cpu()
                seen[rows, steps] = True
            return ids[rows, [P + j for j in steps]].cuda()

        r.sampler = force
        return original(seqs, prefill)

    r.run = call
    try:
        outputs = engine.generate(
            ids[:, :P].tolist(),
            SamplingParams(max_tokens=T, ignore_eos=True),
            use_tqdm=False,
        )
        assert seen.all() and [o["token_ids"] for o in outputs] == ids[:, P:].tolist()
    finally:
        r.run, r.sampler = original, sampler
    return scores


def main():
    root = Path(os.environ["OUT"])
    torch.set_num_threads(4)
    engine = setup("qc7", B, 2, root)
    install(engine)
    ids = (
        tokens_from_file(
            Path(os.environ["DATA"]) / "wikitext-test.arrow", engine.tokenizer, B * 8193
        )
        .view(B, -1)[:, : P + T]
        .cpu()
    )
    report = {}
    for name in dict.fromkeys(["serial", *(sys.argv[1:] or PLANS)]):
        s = measure(engine, ids, name)
        if name == "serial":
            ref = s
        kl = []
        for a, b in zip(ref, s, strict=True):
            a, b = a.double(), b.double()
            kl.append((a.exp() * (a - b)).sum(-1))
        kl = torch.stack(kl)
        report[name] = {
            "ppl": float((-s.gather(2, ids[:, P:, None]).mean()).exp()),
            "kl": kl.mean().item(),
            "max_kl": kl.max().item(),
            "agreement": float((ref.argmax(-1) == s.argmax(-1)).float().mean()),
            "exact": torch.equal(ref, s),
        }
        del s
        print(name, report[name], flush=True)
        save(root / "quality.json", report)


if __name__ == "__main__":
    main()
