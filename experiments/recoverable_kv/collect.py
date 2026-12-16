"""Collect independent WikiText prefixes for routing supervision and evaluation."""
import argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from snapshot import extract, tokens_from_file


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True).cuda().eval().requires_grad_(False)
    args.output.mkdir(exist_ok=True, parents=True)
    for split, count in (("train", 5), ("test", 2)):
        tokens = tokens_from_file(args.data / f"wikitext-{split}.arrow", tokenizer, count * 8192)
        for layer in (14, 27):
            traces = [extract(model, block, layer, 128) for block in tokens.split(8192)]
            weight = model.model.layers[layer].self_attn.o_proj.weight.detach().cpu()
            torch.save((traces, weight), args.output / f"{split}-{layer}.pt")
            print(split, layer, flush=True)
