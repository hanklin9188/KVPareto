"""Extract real post-RoPE Q/K/V from disjoint Qwen3 calibration/test texts."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


def tokens_from_file(path, tokenizer, count):
    if Path(path).suffix == ".arrow":
        import pyarrow as pa
        with pa.memory_map(str(path), "r") as source:
            texts = pa.ipc.open_stream(source).read_all()["text"].to_pylist()
    else:
        texts = Path(path).read_text().splitlines()
    tokens = []
    for text in texts:
        if text and text.strip():
            tokens.extend(tokenizer.encode(text + "\n", add_special_tokens=False))
        if len(tokens) >= count:
            break
    if len(tokens) < count:
        raise ValueError("Not enough tokens")
    return torch.tensor(tokens[:count], device="cuda", dtype=torch.long)


@torch.inference_mode()
def extract(model, tokens, layer_index, queries):
    module = model.model.layers[layer_index].self_attn
    state = {}

    def positions(module, args, kwargs):
        state["position_embeddings"] = kwargs["position_embeddings"]

    def query(module, args, output):
        q = output[:, -queries:].transpose(1, 2)
        cos, sin = state["position_embeddings"]
        q, _ = apply_rotary_pos_emb(q, q, cos[:, -queries:], sin[:, -queries:])
        state["q"] = q[0].transpose(0, 1).contiguous().cpu()

    before = module.register_forward_pre_hook(positions, with_kwargs=True)
    after = module.q_norm.register_forward_hook(query)
    try:
        outputs = model.model(tokens[None], use_cache=True)
    finally:
        before.remove()
        after.remove()
    cache = outputs.past_key_values.layers[layer_index]
    return {
        "k": cache.keys[0].transpose(0, 1).contiguous().cpu(),
        "v": cache.values[0].transpose(0, 1).contiguous().cpu(),
        "q": state["q"],
        "lengths": torch.arange(len(tokens) - queries + 1, len(tokens) + 1, dtype=torch.int32),
        "token_sha256": hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--calibration-text", required=True)
    p.add_argument("--test-text", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--layer", type=int, default=14, help="Zero-based layer")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--calibration-context", type=int, default=2048)
    p.add_argument("--queries", type=int, default=32)
    args = p.parse_args()
    if Path(args.calibration_text).resolve() == Path(args.test_text).resolve():
        raise ValueError("Use disjoint calibration/test files")
    if not 1 < args.queries <= min(args.context, args.calibration_context):
        raise ValueError("Invalid query count")
    if Path(args.output).exists():
        raise ValueError("Refusing to overwrite snapshot")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    ).cuda().eval().requires_grad_(False)
    if model.config.model_type != "qwen3" or not 0 <= args.layer < model.config.num_hidden_layers:
        raise ValueError("Requires a valid Qwen3 layer")
    if max(args.context, args.calibration_context) > model.config.max_position_embeddings:
        raise ValueError("Context exceeds model limit")
    calibration = extract(model, tokens_from_file(args.calibration_text, tokenizer, args.calibration_context),
                          args.layer, args.queries)
    test = extract(model, tokens_from_file(args.test_text, tokenizer, args.context), args.layer, args.queries)
    payload = {"args": vars(args), "calibration": calibration, "test": test,
               "output_weight": model.model.layers[args.layer].self_attn.o_proj.weight.detach().cpu()}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    print(json.dumps({"output": str(out), "k_shape": list(test["k"].shape),
                      "q_shape": list(test["q"].shape), "layer": args.layer}, indent=2))


if __name__ == "__main__":
    main()
