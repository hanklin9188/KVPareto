"""Score the same 512 target positions outside the timed generation pass."""

import json
import os
import sys
from pathlib import Path

import torch
from nanovllm.engine.scheduler import Scheduler

from live_pair import force
from scale_run import Nano


def main():
    model, arm = sys.argv[1:]
    if model != "llama":
        raise ValueError("Use llama")
    root = Path(os.environ["OUT"])
    torch.set_num_threads(6)
    score(Nano(os.environ["LARGE"], arm).e, root, model, arm)


def score(llm, root, model, arm):
    ids = json.loads((root / (model + ".ids")).read_text())
    prompts = [ids[8064 * i : 8064 * (i + 1)] for i in range(4)]
    # Score the next 128 tokens after each prompt, including the boundary into
    # the following WikiText segment for the first three examples.
    targets = [ids[8064 * i : 8064 * i + 128] for i in range(1, 5)]
    llm.scheduler = Scheduler(llm.model_runner.config)
    scores = force(llm, torch.cat((torch.tensor(prompts), torch.tensor(targets)), 1))
    base = root / f"{model}.reference.pt"
    if arm == "dense":
        torch.save(scores, base)
    ref = torch.load(base, weights_only=True)
    kl = []
    for a, b in zip(ref, scores, strict=True):
        a, b = a.double().log_softmax(-1), b.double().log_softmax(-1)
        kl.append((a.exp() * (a - b)).sum(-1))
    metrics = {
        "ppl": float(
            (-scores.gather(2, torch.tensor(targets)[:, :, None]).mean()).exp()
        ),
        "kl": torch.stack(kl).mean().item(),
        "top1": float((ref.argmax(-1) == scores.argmax(-1)).float().mean()),
    }
    print(model, arm, metrics, flush=True)
    (root / f"quality_{model}_{arm}.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
