"""Force identical tokens through nano-vLLM's scheduler and measure output drift."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from snapshot import tokens_from_file

from nanovllm import LLM, SamplingParams


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "mode",
        choices=[
            "dense",
            "gradient",
            "kl",
            "kl_mma",
            "stream16",
            "stream8",
            "stream4",
            "mixed",
            "vonly",
        ],
    )
    parser.add_argument("--length", type=int, choices=[8192, 16384], default=16384)
    args = parser.parse_args()
    b, n = 4, args.length
    folder = args.out.parent / "unified" if args.mode == "gradient" else args.out
    if args.mode in ("mixed", "vonly"):
        folder = args.out / ("checkpoint" if args.mode == "mixed" else args.mode)
    stream = args.mode.startswith("stream") or args.mode in ("mixed", "vonly")
    llm = LLM(
        args.model,
        max_num_seqs=b,
        max_model_len=n,
        max_num_batched_tokens=b * n,
        metric_cache=None if args.mode == "dense" else str(folder),
        metric_mma=args.mode == "kl_mma",
        metric_stream=stream,
        metric_bits=int(args.mode[6:]) if args.mode.startswith("stream") else 16,
    )
    measure_quality(args, llm)


@torch.inference_mode()
def measure_quality(args, llm):
    b, n = 4, args.length
    skip = 167000 if n == 16384 else 116000 + 8193
    ids = tokens_from_file(
        args.data / "wikitext-test.arrow", llm.tokenizer, skip + b * (n + 1)
    )[skip:].view(b, n + 1)
    digest = hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
    targets = ids[:, n - 128 + 1 :].T.contiguous().cuda()
    lp = []

    def force(logits, temperatures):
        labels = targets[len(lp)]
        lp.append(logits.float().log_softmax(-1).cpu())
        return labels

    llm.model_runner.sampler = force
    out = llm.generate(
        ids[:, : n - 128 + 1].tolist(),
        SamplingParams(max_tokens=128, ignore_eos=True),
        use_tqdm=False,
    )
    assert [o["token_ids"] for o in out] == targets.T.tolist()
    path = args.out / f"teacher_{n}.pt"
    lp = torch.stack(lp)
    if args.mode == "dense":
        torch.save({"digest": digest, "lp": lp}, path)
    teacher = torch.load(path, weights_only=True, map_location="cpu")
    assert teacher["digest"] == digest
    ref = teacher["lp"]
    # Compare chunks to cap host and GPU scratch space.
    kl = []
    for old, new in zip(ref.split(4), lp.split(4), strict=True):
        old, new = old.cuda().double(), new.cuda().double()
        kl.append((old.exp() * (old - new)).sum(-1).cpu())
    kl = torch.cat(kl)
    assert kl[0].abs().max() < 1e-6
    result = {
        "mode": args.mode,
        "length": n,
        "hash": digest,
        "ppl": (-lp.gather(2, targets.cpu()[..., None]).mean()).exp().item(),
        "agreement": (lp.argmax(-1) == ref.argmax(-1)).float().mean().item(),
        "kl": kl.mean().item(),
        "token_kl": kl.T.tolist(),
    }
    print(args.mode, result["ppl"], result["agreement"], result["kl"], flush=True)
    (args.out / f"native_{n}_{args.mode}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
