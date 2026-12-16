"""Exploratory Llama 3B follow-up, using new test offsets and inverted timing order."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

from nanovllm import LLM

from layer_native import DATA, B, N, timed
from layer_solver import capture
from output_report import ROOT
from portable_search import quality, save
from serve_quality import measure_quality


def main():
    stage = sys.argv[1]
    root = Path(os.environ["CONFIRM"])
    path = ROOT / "large"
    kwargs = (
        {}
        if stage == "dense"
        else {"metric_stream": True, "metric_cache": str(path / "fixed")}
    )
    llm = LLM(
        os.environ["LARGE"],
        max_num_seqs=B,
        max_model_len=N,
        max_num_batched_tokens=B * N,
        **kwargs,
    )
    for mode in ["dense"] if stage == "dense" else ["fixed", "swap"]:
        if mode == "swap":
            capture(llm, path, mode)
        t = timed(llm, "test")
        sampler = llm.model_runner.sampler
        for i in range(4):
            out = root / f"block{i}"
            out.mkdir(exist_ok=True, parents=True)
            llm.scheduler.block_manager.hash_to_block_id.clear()
            measure_quality(
                SimpleNamespace(mode=mode, out=out, data=DATA, length=N),
                llm,
                "test",
                (24 + i * B) * (N + 1),
            )
        llm.model_runner.sampler = sampler
        q = quality(root, mode, 4, N)
        print(mode, t["tps"], q["ppl"], q["kl"], flush=True)
        save(root / f"{mode}.json", {**t, **q})


if __name__ == "__main__":
    main()
