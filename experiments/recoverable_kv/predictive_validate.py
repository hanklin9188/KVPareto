"""Measure actual next-token KL after one layer's KV cache is changed on test contexts."""

import copy
import hashlib
import json
import sys
from pathlib import Path

import torch
from corpus_eval import encode
from snapshot import tokens_from_file
from transformers import AutoModelForCausalLM, AutoTokenizer

WIDTHS = ((8, 8), (8, 4), (4, 8))


@torch.inference_mode()
def measure(model, ids):
    past = model.model(ids[None, :-1], use_cache=True).past_key_values

    def next_logp(index=None, widths=None):
        # DynamicLayer.update appends K/V by replacing the tensor attributes.
        state = copy.copy(past)
        state.layers = [copy.copy(layer) for layer in past.layers]
        if index is not None:
            layer = state.layers[index]
            stop = ((len(ids) - 1) // 256) * 256
            pages = []
            for name in ("keys", "values"):
                buf = getattr(layer, name).contiguous().clone()
                setattr(layer, name, buf)
                pages.append(buf[0, :, 256:stop].view(8, -1, 256, 128))
            k, v = encode(*pages, {}, 128, *widths)
            pages[0].copy_(k)
            pages[1].copy_(v)
        logits = model(
            input_ids=ids[None, -1:], past_key_values=state, use_cache=True
        ).logits
        return logits[0, 0].double().log_softmax(-1)

    base = next_logp()
    rows = []
    for i in range(len(past.layers)):
        kl = []
        for widths in WIDTHS:
            p = next_logp(i, widths)
            kl.append((base.exp() * (base - p)).sum())
        rows.append(torch.stack(kl))
    assert torch.equal(base, next_logp())
    return torch.stack(rows).cpu().tolist()


def main():
    path, data, folder = sys.argv[1:]
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    ids = tokens_from_file(
        Path(data) / "wikitext-test.arrow",
        AutoTokenizer.from_pretrained(path),
        8 * 8192,
    )
    rows = []
    for i, doc in enumerate(ids.view(8, 8192)):
        rows.append(
            {
                "index": i,
                "hash": hashlib.sha256(str(doc.tolist()).encode()).hexdigest(),
                "kl": measure(model, doc),
            }
        )
        print("KL", i, flush=True)
    (Path(folder) / "interventions.json").write_text(
        json.dumps({"widths": WIDTHS, "contexts": rows}, allow_nan=False)
    )


if __name__ == "__main__":
    main()
