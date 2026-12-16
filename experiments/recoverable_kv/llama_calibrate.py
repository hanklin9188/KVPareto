"""Fit Llama post-RoPE sketches and evaluate joint layout changes on held-out KV prefixes."""

import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from calibration import N, digest
from fused_calibrate import profile
from hash_groups import geometry
from qc_measure import language
from snapshot import tokens_from_file

ROOT = Path(os.environ["OUT"])
BASE = [256, 8, 8, 0]
OPTIONS = [BASE, [224, 8, 8, 0], [192, 8, 8, 0], [128, 8, 8, 0], [128, 8, 4, 3]]


def save(name, obj):
    (ROOT / f"{name}.json").write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n"
    )


def trace(model, ids):
    qs = []
    pos = torch.arange(N, device="cuda")[None]
    cos, sin = model.model.rotary_emb(model.model.embed_tokens(ids[None]), pos)

    def capture(_, inputs, out):
        q = out[0, -256:].view(1, 256, 24, 128).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos[:, -256:], sin[:, -256:])
        qs.append(q[0].transpose(0, 1).contiguous())

    hooks = [
        layer.self_attn.q_proj.register_forward_hook(capture)
        for layer in model.model.layers
    ]
    try:
        cache = model.model(ids[None], use_cache=True).past_key_values
    finally:
        for h in hooks:
            h.remove()
    return [
        (
            c.keys[0].transpose(0, 1).contiguous(),
            c.values[0].transpose(0, 1).contiguous(),
            q,
        )
        for c, q in zip(cache.layers, qs, strict=True)
    ]


def setup():
    path = os.environ["LARGE"]
    tok = AutoTokenizer.from_pretrained(path)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    assert (
        model.config.num_attention_heads == 24
        and model.config.num_key_value_heads == 8
        and len(model.model.layers) == 28
    )
    return model, tok


def blocks(tok, split, count):
    return tokens_from_file(
        Path(os.environ["DATA"]) / f"wikitext-{split}.arrow", tok, count * (N + 1)
    ).view(count, -1)


def fit(model, tok):
    train = blocks(tok, "train", 2)
    inputs = [trace(model, x[:N]) for x in train]
    gs = []
    for i, (k, v, q) in enumerate(inputs[0]):
        qs = torch.cat((q, inputs[1][i][2]))
        g = geometry(k, qs, 2900 + i)
        gs.append({"query_hash": g["query_hash"].bfloat16().contiguous()})
    torch.save(gs, ROOT / "sketches.pt")
    flush = torch.empty(96 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    costs = []
    for config in OPTIONS:
        runs = [
            profile(inputs[0][i], gs[i], config, flush, hf=model.config)
            for i in (0, 13, 27)
        ]
        costs.append(runs)
        print(
            "profile",
            config,
            [(r["pack_us"], r["decode_us"]) for r in runs],
            flush=True,
        )
    save("profile", {"train": [digest(x[:N]) for x in train], "costs": costs})


def layouts():
    result = {"0": {"layout": [BASE] * 28}}
    for i in range(28):
        for j in range(1, len(OPTIONS)):
            row = [BASE] * 28
            row[i] = OPTIONS[j]
            result[f"{i}_{j}"] = {"layout": row}
    return result


@torch.inference_mode()
def main():
    model, tok = setup()
    phase = sys.argv[1]
    if phase == "fit":
        fit(model, tok)
    gs = torch.load(ROOT / "sketches.pt", weights_only=True)
    if phase in ("fit", "screen"):
        wiki = []
        for ids in blocks(tok, "validation", 2):
            wiki.append(language(model, ids, gs, layouts()))
            print("screen", len(wiki), flush=True)
            save("screen", wiki)
    else:
        from llama_search import evaluate

        evaluate(model, tok, gs, phase)


if __name__ == "__main__":
    main()
