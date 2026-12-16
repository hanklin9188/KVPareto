import argparse
import hashlib
from pathlib import Path

import torch
from flash_attn import flash_attn_with_kvcache
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from snapshot import tokens_from_file

N, PAGE, STEPS = 8192, 256, 128


def trace(model, ids):
    queries, hooks = [], []
    cos, sin = model.model.rotary_emb(
        model.model.embed_tokens(ids[None]), torch.arange(N, device="cuda")[None]
    )

    def capture(module, inputs, output):
        q = output[:, -STEPS:].transpose(1, 2)
        rotated, _ = apply_rotary_pos_emb(q, q, cos[:, -STEPS:], sin[:, -STEPS:])
        queries.append(rotated[0].transpose(0, 1).contiguous())

    for layer in model.model.layers:
        hooks.append(layer.self_attn.q_norm.register_forward_hook(capture))
    try:
        result = model.model(ids[None], use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    return [
        (
            c.keys[0].transpose(0, 1).contiguous(),
            c.values[0].transpose(0, 1).contiguous(),
            q,
        )
        for c, q in zip(result.past_key_values.layers, queries, strict=True)
    ], result.last_hidden_state


def flash(q, k, v, lengths, table):
    return flash_attn_with_kvcache(
        q[:, None],
        k.view(-1, PAGE, 8, 128),
        v.view(-1, PAGE, 8, 128),
        cache_seqlens=lengths,
        block_table=table,
        causal=True,
    )[:, 0]


def setup():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    cfg = model.config
    assert (
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        cfg.num_attention_heads,
        cfg.head_dim,
    ) == (28, 8, 16, 128)

    def read(split, count):
        return tokens_from_file(args.data / f"wikitext-{split}.arrow", tok, count)

    return args, model, read


def digest(ids):
    return hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
