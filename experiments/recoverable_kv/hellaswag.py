"""Zero-shot conditional likelihood over all validation choices."""

import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def clean(s):
    return re.sub(r"\[.*?\]", "", s.strip().replace(" [title]", ". ")).replace(
        "  ", " "
    )


@torch.inference_mode()
def main():
    model_path, folder = sys.argv[1:]
    folder = Path(folder)
    tok = AutoTokenizer.from_pretrained(model_path)
    rows = pq.read_table(folder / "hella.parquet").to_pylist()
    items = []
    for i, row in enumerate(rows):
        context = clean(
            row["activity_label"]
            + ": "
            + row["ctx_a"]
            + " "
            + row["ctx_b"].capitalize()
        )
        prefix = tok.encode(context, add_special_tokens=False)
        for j, ending in enumerate(row["endings"]):
            tail = clean(ending)
            ids = prefix + tok.encode(" " + tail, add_special_tokens=False)
            items.append((len(ids), ids, len(prefix), i * 4 + j, len(tail)))
    items.sort(key=lambda t: t[0])
    print("max length", items[-1][0], flush=True)
    assert items[-1][0] <= 512, "Long items require rolling evaluation"
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    scores = torch.empty(len(items), 2, device="cuda")
    for start in range(0, len(items), 64):
        group = items[start : start + 64]
        n = group[-1][0]
        ids = torch.tensor([x + [0] * (n - m) for m, x, *_ in group], device="cuda")
        h = model.model(ids[:, :-1], use_cache=False).last_hidden_state
        rows_idx = []
        cols = []
        for a, (m, _, p, _, _) in enumerate(group):
            rows_idx.extend([a] * (m - p))
            cols.extend(range(p - 1, m - 1))
        ix = torch.tensor(rows_idx, device="cuda")
        iy = torch.tensor(cols, device="cuda")
        pieces = []
        for u, v in zip(ix.split(1024), iy.split(1024), strict=True):
            pieces.append(
                torch.nn.functional.cross_entropy(
                    model.lm_head(h[u, v]).float(), ids[u, v + 1], reduction="none"
                )
            )
        nll = torch.zeros(len(group), device="cuda").scatter_add_(
            0, ix, torch.cat(pieces)
        )
        indices = torch.tensor([t[3] for t in group], device="cuda")
        scores[indices, 0] = -nll
        scores[indices, 1] = -nll / torch.tensor(
            [max(1, t[4]) for t in group], device="cuda"
        )
        if start % 6400 == 0:
            print(start, flush=True)
    answers = torch.tensor([int(row["label"]) for row in rows])
    correct = (scores.view(-1, 4, 2).argmax(1).cpu() == answers[:, None]).sum(0)
    result = {
        "total": len(rows),
        "max_length": items[-1][0],
        "correct": correct.tolist(),
        "accuracy": (correct.double() / len(rows)).tolist(),
    }
    print(result)
    (folder / "hellaswag.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
