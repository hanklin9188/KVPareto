"""Fixed 8K cohorts with bounded prefill waves and full decode graphs."""

import os
import shutil
import sys
from pathlib import Path
from time import perf_counter

import torch
from nanovllm import LLM, SamplingParams

from portable_search import read, save
from snapshot import tokens_from_file


def setup(mode, b, w, folder):
    from nanovllm.recoverable import serving

    original = serving.allocate
    try:
        return _setup(mode, b, w, folder)
    finally:
        serving.allocate = original


def _setup(mode, b, w, folder):
    if b % w or w < 1:
        raise ValueError("Use complete waves")
    opts = {}
    if mode != "dense":
        from fused_layout import install

        qc = Path(os.environ.get("QC", "../../artifacts/qc"))
        for file in ["decision.json", "geometry.pt"]:
            shutil.copy(qc / file, folder / file)
        decision = read(folder / "decision.json")
        if decision["robust"] != "31":
            raise ValueError("QC31 decision required")
        if mode == "qc7":
            # The deployable layout is derived from the selected mask.
            save(folder / "decision.json", {"robust": "7"})
        opts.update(metric_cache=str(install(folder, "qc")), metric_stream=True)
        if mode not in ("qc", "qc7"):
            from execution_kernel import configure

            configure(mode)
    return LLM(
        os.environ["MODEL"],
        max_model_len=8192,
        max_num_seqs=b,
        max_num_batched_tokens=w * 8192,
        exact_batch_cache=True,
        **opts,
    )


def bench(mode, b, w, folder, engine=None):
    torch.manual_seed(42)
    if engine is None:
        engine = setup(mode, b, w, folder)
    r = engine.model_runner
    assert b in r.graphs
    ids = (
        tokens_from_file(
            Path(os.environ["DATA"]) / "wikitext-test.arrow", engine.tokenizer, b * 8193
        )
        .view(b, -1)[:, :8064]
        .tolist()
    )
    old = r.run

    def run(seqs, is_prefill):
        out = old(seqs, is_prefill)
        events.append((len(seqs), is_prefill, perf_counter()))
        return out

    r.run = run
    layers = [
        m.window
        for m in r.model.modules()
        if hasattr(m, "window") and m.window is not None
    ]
    kv = (
        sum(m.reader.cache.memory()["persistent_cache_bytes"] for m in layers)
        if layers
        else r.kv_cache.nbytes
    )
    scratch = sum(m.reader.workspace_bytes() for m in layers)
    samples = []
    for i in range(4):
        events = []
        engine.scheduler.block_manager.hash_to_block_id.clear()
        torch.cuda.synchronize()
        start = perf_counter()
        result = engine.generate(
            ids, SamplingParams(max_tokens=128, ignore_eos=True), use_tqdm=False
        )
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        assert len(result) == b and all(len(x["token_ids"]) == 128 for x in result)
        assert [(n, p) for n, p, _ in events] == [(w, True)] * (b // w) + [
            (b, False)
        ] * 127
        first = [1000 * (t - start) for _, p, t in events if p]
        steps = [
            1000 * (events[j][2] - events[j - 1][2]) for j in range(b // w, len(events))
        ]
        samples.append(
            {
                "seconds": elapsed,
                "tps": b * 128 / elapsed,
                "decode_tps": 1000 * b * 127 / sum(steps),
                "ttft_ms": first,
                "step_ms": steps,
            }
        )
        print(mode, b, w, i, round(samples[-1]["tps"], 2), flush=True)
    r.run = old
    return {
        "kv": kv,
        "scratch": scratch,
        "peak_allocated": torch.cuda.max_memory_allocated(),
        "peak_reserved": torch.cuda.max_memory_reserved(),
        "samples": samples,
    }


if __name__ == "__main__":
    mode, b, w = sys.argv[1:]
    b, w = int(b), int(w)
    folder = Path(os.environ["OUT"]) / f"{mode}_{b}_{w}"
    folder.mkdir(exist_ok=True, parents=True)
    try:
        row = bench(mode, b, w, folder)
    except (MemoryError, torch.cuda.OutOfMemoryError) as e:
        row = {"capacity_error": str(e).split(".")[0]}
    save(folder / "run.json", dict(mode=mode, b=b, w=w, **row))
