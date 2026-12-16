"""Check the uncompressed runtime against independent Transformers BF16 logits."""

import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from calibration import digest
from snapshot import tokens_from_file


@torch.inference_mode()
def check(weights, root):
    tok = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            weights,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    ids = tokens_from_file(
        Path(os.environ["DATA"]) / "wikitext-validation.arrow", tok, 16 * 8193
    ).view(16, -1)[12:]
    teacher = torch.load(
        root / "validation/block0/teacher_8192.pt",
        weights_only=True,
        map_location="cpu",
    )
    assert teacher["digest"] == digest(ids)
    scores = []
    for j, row in enumerate(ids):
        logits = (
            model(row[None, :-1], use_cache=False, logits_to_keep=128).logits[0].float()
        )
        lp = logits.log_softmax(-1)
        native = teacher["lp"][:, j].cuda()
        kl = (lp.exp() * (lp - native)).sum(-1).mean().item()
        agree = (lp.argmax(-1) == native.argmax(-1)).float().mean().item()
        scores.append({"hf_to_native_kl": kl, "agreement": agree})
    out = {
        "architecture": model.config.architectures[0],
        "source": Path(weights).name,
        "hash": teacher["digest"],
        "blocks": scores,
    }
    (root / "reference.json").write_text(json.dumps(out, indent=2) + "\n")
    print(root, scores, flush=True)


if __name__ == "__main__":
    for name, env in (("llama", "LLAMA"), ("smol", "SMOL"), ("qwen", "MODEL")):
        check(os.environ[env], Path(os.environ["OUT"]) / name)
        torch.cuda.empty_cache()
