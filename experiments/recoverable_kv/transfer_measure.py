"""Matched full-factorial page quantization, independent of head and layer counts."""

import copy
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from calibration import digest
from corpus_eval import encode
from snapshot import tokens_from_file

N = 2048
SUFFIX = 256
STEPS = 128


def variant(k, v, kb, vb):
    def pages(x):
        return x[:, :, 256:].unflatten(2, (-1, 256))

    a, b = encode(pages(k), pages(v), kb, vb)
    return tuple(
        torch.cat((x[:, :, :256], y.flatten(2, 3)), 2) for x, y in ((k, a), (v, b))
    )


def block(model, ids, stress):
    base = model.model(ids[None, : N - SUFFIX], use_cache=True).past_key_values
    layers = base.layers
    saved = [(l.keys, l.values) for l in layers]
    answers = {}
    ref = None
    for kb, vb in [(4, 4)] if stress else [(8, 8), (8, 4)]:
        bank = [variant(k, v, kb, vb) for k, v in saved]
        records = []
        for mask in range(64):
            if mask == 0 and ref is not None:
                records.append(answers["8"][0])
                continue
            cache = copy.copy(base)
            cache.layers = [copy.copy(l) for l in layers]
            for i, l in enumerate(cache.layers):
                l.keys, l.values = (
                    bank[i] if mask & (1 << (6 * i // len(layers))) else saved[i]
                )
            logits = model(
                ids[None, N - SUFFIX : N],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=STEPS,
            ).logits[0]
            lp = logits.float().log_softmax(-1)
            if ref is None:
                ref = lp
            nll = -lp.gather(1, ids[N - STEPS + 1 :, None]).mean()
            kl = (ref.exp() * (ref - lp)).sum(-1).mean()
            records.append([nll.item(), kl.item()])
        answers["44" if stress else str(vb)] = records
    return {"hash": digest(ids), "scores": answers}


@torch.inference_mode()
def main():
    model_dir, data, out = map(Path, sys.argv[1:4])
    stress = sys.argv[4:] == ["--stress"]
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    result = {
        "snapshot": model_dir.name,
        "layers": model.config.num_hidden_layers,
        "arch": model.config.architectures[0],
        "torch": torch.__version__,
    }
    for split, offset in [("validation", 0), ("test", 65544)]:
        result[split] = []
        ids = tokens_from_file(
            data / f"wikitext-{split}.arrow", tok, offset + 4 * (N + 1)
        )[offset:]
        for i, row in enumerate(ids.view(4, -1)):
            result[split].append(block(model, row, stress))
            out.write_text(json.dumps(result, allow_nan=False) + "\n")
            print(out, split, i, flush=True)


if __name__ == "__main__":
    main()
