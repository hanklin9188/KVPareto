"""Force identical tokens through nano-vLLM's scheduler and measure output drift."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from nanovllm import LLM, SamplingParams

from serving_modes import MODES, resolve
from snapshot import tokens_from_file


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--length", type=int, choices=[8192, 16384], default=16384)
    args = parser.parse_args()
    b, n = 4, args.length
    folder, stream = resolve(args.out, args.mode)
    llm = LLM(
        args.model,
        max_num_seqs=b,
        max_model_len=n,
        max_num_batched_tokens=b * n,
        metric_cache=None if args.mode == "dense" else str(folder),
        metric_stream=stream,
    )
    measure_quality(args, llm)


@torch.inference_mode()
def measure_quality(
    args, llm, split="test", offset=None, copies=1, changed_prefill=False
):
    b, n = 4, args.length
    skip = 167000 if n == 16384 else 116000 + 8193
    if offset is not None:
        skip = offset
    ids = tokens_from_file(
        args.data / f"wikitext-{split}.arrow", llm.tokenizer, skip + b * (n + 1)
    )[skip:].view(b, n + 1)
    digest = hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
    targets = ids[:, n - 128 + 1 :].T.contiguous().cuda()
    lp = []

    # Replay a larger captured graph without pretending repeated prompts
    # are new evidence. Check every slot against the first cohort.
    prefix = []
    admitted = 0
    if copies < 1:
        raise ValueError("Invalid replication count")

    def force(logits, temperatures):
        nonlocal admitted
        scores = logits.float().log_softmax(-1)
        if admitted < b * copies:
            lo = admitted
            admitted += len(logits)
            labels = targets[0].repeat(copies)[lo:admitted]
            prefix.append(scores)
            if admitted < b * copies:
                return labels
            scores = torch.cat(prefix) if len(prefix) > 1 else scores
            prefix.clear()
        else:
            labels = targets[len(lp)].repeat(copies)
        if copies > 1:
            # A different GEMM shape can cause small numerical drift across waves.
            torch.testing.assert_close(
                scores, scores[:b].repeat(copies, 1), atol=0.001, rtol=0.001
            )
        lp.append(scores[:b].cpu())
        return labels

    sampler = llm.model_runner.sampler
    llm.model_runner.sampler = force
    try:
        out = llm.generate(
            ids[:, : n - 128 + 1].tolist() * copies,
            SamplingParams(max_tokens=128, ignore_eos=True),
            use_tqdm=False,
        )
    finally:
        llm.model_runner.sampler = sampler
    assert [o["token_ids"] for o in out] == targets.T.tolist() * copies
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
    if not changed_prefill:
        assert kl[0].abs().max() < 1e-6, kl[0]
    else:
        print("prefill KL", kl[0].tolist(), flush=True)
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
