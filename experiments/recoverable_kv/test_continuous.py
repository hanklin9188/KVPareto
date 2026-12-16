"""Exercise online arrivals, rollover, waiting, reuse and slot reordering."""

import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from nanovllm import LLM, SamplingParams


def main():
    folder = Path(sys.argv[2])
    bits = "mixed" if sys.argv[3] == "mixed" else int(sys.argv[3])
    llm = LLM(
        sys.argv[1],
        metric_cache=str(folder),
        metric_stream=True,
        metric_bits=16 if bits == "mixed" else bits,
        max_model_len=1024,
        max_num_seqs=2,
        max_num_batched_tokens=2048,
    )
    cases = [(254, 6), (510, 270), (765, 17), (43, 5), (512, 15)]
    prompts = [
        [100 + i] + [200 + (j + i) % 97 for j in range(n - 1)]
        for i, (n, _) in enumerate(cases)
    ]
    params = [SamplingParams(max_tokens=m, ignore_eos=True) for _, m in cases]
    try:
        llm.add_request([10] * 1024, SamplingParams(max_tokens=2))
        raise AssertionError("overflow admitted")
    except ValueError:
        assert llm.is_finished()
    runner = llm.model_runner
    original = runner.run

    def track(seqs, prefill):
        nonlocal active
        active = seqs
        return original(seqs, prefill)

    active = []
    runner.run = track
    records = None

    def force(logits, temperatures):
        if records is not None:
            for seq, x in zip(active, logits, strict=True):
                records[seq[0] - 100].append(x.detach().clone())
        return torch.full((len(active),), 137, device="cuda", dtype=torch.long)

    runner.sampler = force

    def submit(i):
        llm.add_request(prompts[i], params[i])

    def serial():
        for i in range(len(cases)):
            submit(i)
            while not llm.is_finished():
                llm.step()

    def online(split=False):
        submit(0)
        if split:
            llm.step()
        submit(1)
        llm.step()
        submit(2)
        submit(3)
        reordered = False
        full = False
        finished = 0
        while not llm.is_finished():
            full |= bool(llm.scheduler.waiting and len(llm.scheduler.running) == 2)
            done, tokens = llm.step()
            if tokens < 0 and [s.metric_slot for s in active] == [1, 0]:
                reordered = True
            if done and not finished:
                submit(4)
            finished += len(done)
        assert full and reordered and finished == len(cases)

    def record(fn):
        nonlocal records
        records = [[] for _ in cases]
        fn()
        tensors = [torch.stack(group).cpu() for group in records]
        records = None
        return tensors

    ref = record(serial)
    actual = record(online)
    isolated = record(lambda: online(split=True))
    same_prefill = []
    drift = []
    agreement = []
    for (_, m), x, y, z in zip(cases, ref, actual, isolated, strict=True):
        assert x.shape == y.shape and len(y) == m and torch.isfinite(y).all()
        agreement.append((x.argmax(-1) == y.argmax(-1)).float().mean().item())
        # Separate the batch-shape change in prefill from KV slot reordering.
        same_prefill.append((x.argmax(-1) == z.argmax(-1)).float().mean().item())
        drift.append(
            {
                "mixed_first_mean_abs": (x[0].float() - y[0].float())
                .abs()
                .mean()
                .item(),
                "same_prefill_max_step_mae": (x.float() - z.float())
                .abs()
                .mean(-1)
                .max()
                .item(),
            }
        )
        assert (
            same_prefill[-1] > 0.98 and drift[-1]["same_prefill_max_step_mae"] < 1.0e-4
        ), drift
        if len(agreement) > 2:
            assert agreement[-1] > 0.98, agreement
    trials = {"serial": [], "online": []}
    for i in range(3):
        for fn in (serial, online) if i % 2 == 0 else (online, serial):
            torch.cuda.synchronize()
            t = perf_counter()
            fn()
            torch.cuda.synchronize()
            trials[fn.__name__].append(perf_counter() - t)
    result = {
        "bits": bits,
        "requests": cases,
        "agreement": agreement,
        "same_prefill": same_prefill,
        "drift": drift,
        "seconds": trials,
        "median_tps": {
            k: sum(m for _, m in cases) / median(v) for k, v in trials.items()
        },
    }
    print(result)
    (folder.parent / f"continuous_{bits}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
