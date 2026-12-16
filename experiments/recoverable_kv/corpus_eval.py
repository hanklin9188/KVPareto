"""Causal blocked teacher forcing. Reconstruct only pages preceding each query block."""

import gzip
import hashlib
import json
import math
import sys
import types
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from flash_attn import flash_attn_func
from nanovllm.recoverable.serving import read_plan
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


def quant(x, bits):
    if bits == 16:
        return x
    limit = 2 ** (bits - 1) - 1
    scale = (x.float().abs().amax(-2, keepdim=True) / limit).clamp_min(1e-12)
    return (((x.float() / scale + 0.5).floor().clamp(-limit, limit)) * scale).bfloat16()


def encode(k, v, kb, vb):
    return quant(k, kb), quant(v.transpose(-1, -2), vb).transpose(-1, -2)


def forward(self, hidden_states, position_embeddings, **kwargs):
    assert hidden_states.size(0) == 1 and kwargs.get("past_key_values") is None
    x = hidden_states
    q = self.q_norm(self.q_proj(x).view(1, -1, 16, 128))
    k = self.k_norm(self.k_proj(x).view(1, -1, 8, 128))
    v = self.v_proj(x).view(1, -1, 8, 128)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings, unsqueeze_dim=2)
    n = q.size(1)
    # For each tile use the unmodified current page. No future token
    # contributes to the mean/scale of an already sealed page.
    out = []
    stop = ((n - 1) // 256) * 256
    if self.codec and stop >= 512:
        kb, vb = self.codec

        def pages(a):
            return a[0, 256:stop].view(-1, 256, 8, 128).permute(2, 0, 1, 3)

        ck, cv = encode(pages(k), pages(v), kb, vb)
    for start in range(0, n, 256):
        end = min(n, start + 256)
        out.append(
            flash_attn_func(q[:, start:end], k[:, :end], v[:, :end], causal=True)
        )
        # Delay sealing by whole pages when testing an extended BF16 tail.
        seal = start - 256 * getattr(self, "delay_pages", 0)
        if self.codec and seal >= 256 and end < n:
            j = seal // 256 - 1
            k[0, seal : seal + 256].copy_(ck[:, j].transpose(0, 1))
            v[0, seal : seal + 256].copy_(cv[:, j].transpose(0, 1))
    return self.o_proj(torch.cat(out, 1).flatten(2)), None


def configure(model, path, mode):
    plan = read_plan(path) if mode != "dense" else [(0, 16, 16, 0)] * 28
    for layer, (opt, k, v, delay) in zip(model.model.layers, plan, strict=True):
        a = layer.self_attn
        a.forward = types.MethodType(forward, a)
        a.codec = (k, v) if opt else None
        a.delay_pages = delay


def corpora(data, folder, tok):
    def tokens(text):
        return tok.encode(text, add_special_tokens=False, verbose=False)

    with pa.memory_map(str(data / "wikitext-test.arrow"), "r") as source:
        rows = pa.ipc.open_stream(source).read_all()["text"].to_pylist()
    yield "wiki", [tokens("\n\n".join(rows))], 4096
    ids = []
    with gzip.open(folder / "c4.json.gz", "rt") as f:
        for line in f:
            ids.extend(tokens(json.loads(line)["text"] + "\n\n"))
            if len(ids) >= 65537:
                break
    yield "c4", [ids[:65537]], 4096
    books = pq.read_table(folder / "pg.parquet", columns=["text"])["text"]
    yield "pg19", [tokens(book.as_py())[:16385] for book in books[:8]], 16384


@torch.inference_mode()
def main():
    model_path, data, folder, mode = sys.argv[1:]
    folder = Path(folder)
    tok = AutoTokenizer.from_pretrained(model_path)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    configure(model, folder / mode, mode)
    report = {}
    for name, docs, window in corpora(Path(data), folder, tok):
        counts = []
        sums = []
        for doc in docs:
            for start in range(0, len(doc) - 1, window):
                ids = torch.tensor(doc[start : start + window + 1], device="cuda")
                h = model.model(ids[None, :-1], use_cache=False).last_hidden_state[0]
                loss = 0
                for x, y in zip(h.split(512), ids[1:].split(512), strict=True):
                    loss = loss + torch.nn.functional.cross_entropy(
                        model.lm_head(x).float(), y, reduction="sum"
                    )
                sums.append(loss.item())
                counts.append(len(h))
        assert sum(counts) == sum(len(d) - 1 for d in docs)
        report[name] = {
            "ppl": math.exp(sum(sums) / sum(counts)),
            "count": sum(counts),
            "window": window,
            "hashes": [
                hashlib.sha256(torch.tensor(d).numpy().tobytes()).hexdigest()
                for d in docs
            ],
            "counts": counts,
            "nll": sums,
        }
        print(mode, name, report[name]["ppl"], sum(counts), flush=True)
        (folder / f"ppl_{mode}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    main()
