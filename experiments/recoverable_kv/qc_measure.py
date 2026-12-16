"""Reuse per-layer prefix alternatives, but rerun every downstream layer on the suffix."""

import copy
import json
import os
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer

from calibration import STEPS, N, digest, setup
from corpus_eval import encode
from fused_calibrate import expanded
from fused_page import FusedWindow
from hash_study import pages, write
from qc_design import design
from retrieval_probe import probes


def history(k, v, g, config):
    n, kb, vb, delay = config
    stop = (len(k) // 256 - delay) * 256
    if stop <= 256 or kb == vb == 16 and n == 256:
        return k, v
    if n == 256:
        ck, cv = encode(pages(k, stop), pages(v, stop), kb, vb)
        mid = [x.flatten(1, 2).transpose(0, 1) for x in (ck, cv)]
    else:
        # Groups are page-local. Reuse the 8K sealing kernel on chunks, ignoring padding.
        w = FusedWindow(torch.arange(1, device=k.device), config, g)
        tmp = [
            torch.zeros(8064, 8, 128, dtype=k.dtype, device=k.device) for _ in range(2)
        ]
        parts = [[], []]
        for a in range(256, stop, w.h * 256):
            m = min(w.h * 256, stop - a)
            for dst, src in zip(tmp, (k, v), strict=True):
                dst[256 : 256 + m].copy_(src[a : a + m])
            w.seal(
                *tmp, torch.tensor([0, 8064], device=k.device, dtype=torch.int32), None
            )
            for chunks, y in zip(parts, expanded(w), strict=True):
                chunks.append(y[0, :m])
        mid = [torch.cat(p) for p in parts]
    return tuple(
        torch.cat([x[:256], y.to(x.dtype), x[stop:]])
        for x, y in zip((k, v), mid, strict=True)
    )


def alternatives(model, ids, gs, choices):
    base = model.model(ids[None], use_cache=True).past_key_values
    bank = []
    for i, layer in enumerate(base.layers):
        k, v = [x[0].transpose(0, 1) for x in (layer.keys, layer.values)]
        variants = {}
        for plan in choices.values():
            config = tuple(plan["layout"][i])
            if config in variants:
                continue
            a, b = history(k, v, gs[i], config)
            variants[config] = (a.transpose(0, 1)[None], b.transpose(0, 1)[None])
        bank.append(variants)

    def get(name):
        cache = copy.copy(base)
        cache.layers = [copy.copy(layer) for layer in base.layers]
        if name != "bf16":
            for layer, variants, config in zip(
                cache.layers, bank, choices[name]["layout"], strict=True
            ):
                layer.keys, layer.values = variants[tuple(config)]
        return cache

    return get


def language(model, ids, gs, choices):
    get = alternatives(model, ids[: N - 256], gs, choices)
    result = {}
    for name in ["bf16", *choices]:
        lp = (
            model(
                ids[None, N - 256 : N],
                past_key_values=get(name),
                use_cache=True,
                logits_to_keep=STEPS,
            )
            .logits[0]
            .float()
            .log_softmax(-1)
        )
        if name == "bf16":
            ref = lp
        kl = (ref.exp() * (ref - lp)).sum(-1)
        nll = -lp.gather(1, ids[N - STEPS + 1 :, None]).flatten()
        result[name] = {
            "kl": kl.mean().item(),
            "nll": nll.mean().item(),
            "top1": int((lp.argmax(1) == ref.argmax(1)).sum()),
        }
    return {"hash": digest(ids), "scores": result}


def retrieval(model, tok, ids, target, gs, choices):
    # For a short list of finalists, materialize only one changed cache at a time.
    if len(choices) <= 5:
        base = model.model(ids[None, :-1], use_cache=True).past_key_values

        def get(name):
            cache = copy.copy(base)
            cache.layers = [copy.copy(layer) for layer in base.layers]
            for layer, g, config in zip(
                cache.layers, gs, choices[name]["layout"], strict=True
            ):
                k, v = [x[0].transpose(0, 1) for x in (layer.keys, layer.values)]
                a, b = history(k, v, g, config)
                layer.keys, layer.values = (
                    a.transpose(0, 1)[None],
                    b.transpose(0, 1)[None],
                )
            return cache
    else:
        get = alternatives(model, ids[:-1], gs, choices)
    answers = {}
    for name in choices:
        cache = get(name)
        x = ids[-1:].view(1, 1)
        pred = []
        for _ in range(4):
            x = (
                model(x, past_key_values=cache, use_cache=True)
                .logits[:, -1]
                .argmax(-1, keepdim=True)
            )
            pred.append(x.item())
            if not tok.decode(pred).isdigit():
                break
        match = re.match(r"(\d+)", tok.decode(pred))
        answers[name] = int(match[1]) if match else None
        del cache
    return {"hash": digest(ids), "gold": target, "answers": answers}


@torch.inference_mode()
def main():
    args, model, read = setup()
    root = args.out
    state = torch.load(root / "geometry.pt", map_location="cuda", weights_only=True)
    assert state["hash"] == digest(read("validation", N))
    gs = state["layers"]
    choices = design()
    split = os.environ.get("QC_SPLIT", "cal")
    if split == "cal":
        blocks = read("validation", 12 * (N + 1)).view(12, -1)[6:]
        indices = range(24, 40)
    elif split == "test":
        decision = json.loads((root / "decision.json").read_text())
        choices = {
            name: choices[name]
            for name in dict.fromkeys(
                [
                    "0",
                    "tight",
                    decision["winner"],
                    decision["robust"],
                    decision["additive"],
                ]
            )
        }
        blocks = read("test", 36 * (N + 1)).view(36, -1)[24:]
        indices = [*range(40, 104), *range(136, 200)]
    else:
        raise ValueError(split)
    data = {"wiki": [], "retrieval": []}
    for ids in blocks:
        data["wiki"].append(language(model, ids, gs, choices))
        print(split, "wiki", len(data["wiki"]), flush=True)
        write(root / (split + ".json"), data)
    tok = AutoTokenizer.from_pretrained(args.model)
    for i, ids, target in probes(
        Path(os.environ.get("LONG_DIR", "../../artifacts/mixed")), tok, indices
    ):
        data["retrieval"].append(
            {
                "index": i,
                **retrieval(
                    model, tok, torch.tensor(ids, device="cuda"), target, gs, choices
                ),
            }
        )
        torch.cuda.empty_cache()
        print(split, "retrieval", i, flush=True)
        write(root / (split + ".json"), data)


if __name__ == "__main__":
    main()
