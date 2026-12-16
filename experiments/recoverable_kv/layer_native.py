"""Matched native replay, per-layer attention probes and graph re-capture."""

import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
from nanovllm import LLM, SamplingParams

from layer_solver import OPTIONS
from portable_search import read, save
from serve_quality import measure_quality
from snapshot import tokens_from_file

B, N = 4, 4096

DATA = Path(os.environ.get("DATA", "."))


def sensitivity(args):
    """Approximate packed attention on the final prompt query with BF16 edges."""
    q, k, v = args
    h, d = k.shape[1:]
    q = q.reshape(B, -1, h, q.shape[1] // h, d)[:, -1].float()

    def pages(x, bits, axis):
        z = x.reshape(B, -1, h, d).float().clone()
        p = z[:, 256 : (N - 256)].reshape(B, -1, 256, h, d)
        scale = p.abs().amax(axis, keepdim=True).clamp_min(1e-10) / (
            2 ** (bits - 1) - 1
        )
        p.copy_((p / scale).round() * scale)
        return z

    def att(k, v):
        scores = torch.einsum("bhgd,bthd->bhgt", q, k) * d**-0.5
        return torch.einsum("bhgt,bthd->bhgd", scores.softmax(-1), v)

    ref = att(k.reshape(B, -1, h, d).float(), v.reshape(B, -1, h, d).float())
    return [
        (
            (att(pages(k, a, 2), pages(v, b, 4)) - ref).square().flatten(1).mean(1)
            / ref.square().flatten(1).mean(1).clamp_min(1e-10)
        ).tolist()
        for a, b in OPTIONS
    ]


def generate(engine, ids, steps):
    engine.scheduler.block_manager.hash_to_block_id.clear()
    return engine.generate(
        ids, SamplingParams(max_tokens=steps, ignore_eos=True), use_tqdm=False
    )


def quality(engine, root, mode, split):
    sampler = engine.model_runner.sampler
    try:
        for j in range(2):
            out = root / split / f"block{j}"
            out.mkdir(parents=True, exist_ok=True)
            engine.scheduler.block_manager.hash_to_block_id.clear()
            measure_quality(
                SimpleNamespace(mode=mode, out=out, data=DATA, length=N),
                engine,
                split,
                j * B * (N + 1),
            )
    finally:
        engine.model_runner.sampler = sampler


def timed(engine, split):
    ids = (
        tokens_from_file(
            DATA / f"wikitext-{split}.arrow", engine.tokenizer, B * (N + 1)
        )
        .view(B, -1)[:, : N - 128]
        .tolist()
    )
    times = []
    for _ in range(4):
        torch.cuda.synchronize()
        t = perf_counter()
        out = generate(engine, ids, 128)
        torch.cuda.synchronize()
        times.append(perf_counter() - t)
        assert len(out) == B and all(len(x["token_ids"]) == 128 for x in out)
    return {"seconds": times, "tps": B * 128 / median(times[1:])}


def profile(engine, root, end, name):
    layers = [m for m in engine.model_runner.model.modules() if hasattr(m, "window")]
    probes = []

    def hook(module, args):
        probes.append(sensitivity(args))

    handles = [m.register_forward_pre_hook(hook) for m in layers]
    try:
        ids = tokens_from_file(
            DATA / "wikitext-validation.arrow", engine.tokenizer, end * (N + 1)
        ).view(end, -1)[-B:, : N - 127]
        generate(engine, ids.tolist(), 1)
    finally:
        for handle in handles:
            handle.remove()
    assert len(probes) == len(layers)
    save(root / name, probes)


def dense(engine, root):
    profile(engine, root, 12, "sensitivity.json")
    for split in ("validation", "test"):
        t = timed(engine, split)
        save(root / f"{split}_dense.json", t)
        print(split, t, flush=True)
        quality(engine, root, "dense", split)


def main():
    model, folder, stage = sys.argv[1:]
    if stage not in ("dense", "search"):
        raise ValueError(stage)
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    kwargs = {}
    if stage == "search":
        from layer_solver import plan

        plan(root, "base", [0] * len(read(root / "sensitivity.json")))
        kwargs = {"metric_stream": True, "metric_cache": str(root / "base")}
    engine = LLM(
        model, max_num_seqs=B, max_model_len=N, max_num_batched_tokens=B * N, **kwargs
    )
    if stage == "dense":
        dense(engine, root)
    else:
        from layer_solver import run

        profile(engine, root, 16, "holdout.json")
        run(engine, root)


if __name__ == "__main__":
    main()
