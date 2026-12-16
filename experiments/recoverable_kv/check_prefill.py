"""Measure batch-shape sensitivity on the unmodified dense prefill."""

import json
import sys
from pathlib import Path

import torch

from nanovllm import LLM, SamplingParams


def main():
    engine = LLM(
        sys.argv[1],
        max_num_seqs=2,
        max_model_len=1024,
        max_num_batched_tokens=2048,
        enforce_eager=True,
        gpu_memory_utilization=0.5,
    )
    prompts = [
        [100 + i] + [200 + (j + i) % 97 for j in range(n - 1)]
        for i, n in enumerate((254, 510))
    ]
    records = []

    def save(logits, temperatures):
        records.append(logits.float().cpu())
        return logits.argmax(-1)

    engine.model_runner.sampler = save
    for batch in ([prompts[0]], [prompts[1]], prompts):
        engine.scheduler.block_manager.hash_to_block_id.clear()
        engine.generate(batch, SamplingParams(max_tokens=1), use_tqdm=False)
    drift = (torch.cat(records[:2]) - records[2]).abs().mean(-1).tolist()
    print(drift)
    for bits in (4, 8, 16):
        record = json.loads((Path(sys.argv[2]) / f"continuous_{bits}.json").read_text())
        for d, expected in zip(record["drift"][:2], drift, strict=True):
            assert abs(d["mixed_first_mean_abs"] - expected) < 1.0e-6
    (Path(sys.argv[2]) / "dense_prefill.json").write_text(
        json.dumps({"mae": drift}, indent=2)
    )


if __name__ == "__main__":
    main()
