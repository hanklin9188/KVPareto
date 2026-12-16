"""Last-query Fisher and paragraph-margin sensitivities on disjoint calibration prompts."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from corpus_eval import encode, quant
from flash_attn import flash_attn_func
from retrieval_probe import CAL, digit_ids, probes
from snapshot import tokens_from_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from nanovllm.recoverable.packing import STREAM_MENU

ROOT = Path(__file__).parent / "results/full"


def linearize(model, ids, digits, gold):
    # Keep prefix states fixed, differentiate through all downstream layers of the last query.
    with torch.no_grad():
        cache = model.model(ids[None, :-1], use_cache=True).past_key_values
    inputs = model.model.embed_tokens(ids[None, -1:]).detach().requires_grad_()
    outs, queries, hooks = [], [], []

    def save_input(module, args):
        outs.append(args[0])

    def save_query(module, args, result):
        queries.append(result.detach().transpose(1, 2))

    for layer in model.model.layers:
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(save_input))
        hooks.append(layer.self_attn.q_norm.register_forward_hook(save_query))
    try:
        result = model(inputs_embeds=inputs, past_key_values=cache, use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    logits = result.logits[0, -1].float()
    meta = {}
    if gold is not None:
        target = int(str(gold)[0])
        scores = logits[digits]
        rival = int(
            scores.detach()
            .clone()
            .index_fill(0, torch.tensor([target], device="cuda"), -torch.inf)
            .argmax()
        )
        margin = scores[target] - scores[rival]
        objectives = [margin]
        meta = {"target": target, "rival": rival, "margin": margin.item()}
    else:
        logp = logits.log_softmax(-1)
        samples = torch.multinomial(logp.detach().exp(), 8, replacement=True)
        objectives = logp[samples].unbind()
    gradients = []
    for j, objective in enumerate(objectives):
        g = torch.autograd.grad(objective, outs, retain_graph=j + 1 < len(objectives))
        gradients.append(torch.stack(g).detach().flatten(1).float())
    with torch.no_grad():
        cos, sin = model.model.rotary_emb(
            inputs, torch.tensor([[ids.numel() - 1]], device="cuda")
        )
        traces = []
        for q, layer in zip(queries, result.past_key_values.layers, strict=True):
            q = apply_rotary_pos_emb(q, q, cos, sin)[0].transpose(1, 2)
            k, v = [
                x.detach().transpose(1, 2).contiguous()
                for x in (layer.keys, layer.values)
            ]
            traces.append((q, k, v))
    return traces, torch.stack(gradients), meta


@torch.no_grad()
def deltas(trace, geo, options):
    q, k, v = trace

    def attn(keys, values):
        return flash_attn_func(q, keys, values).float().flatten()

    dense = attn(k, v)
    keys, values = {}, {}
    out = []
    for x in options:
        opt, kb, vb, delay = x["opt"], x["k"], x["v"], x["delay"]
        if not opt:
            out.append(torch.zeros_like(dense))
            continue
        stop = ((k.size(1) - 1) // 256 - delay) * 256
        assert stop > 256
        if (kb, delay) not in keys:
            kt = k if kb == 16 else k.clone()
            if kb != 16:
                part = kt[0, 256:stop].view(-1, 256, 8, 128).permute(2, 0, 1, 3)
                part.copy_(quant(part, kb))
            keys[kb, delay] = kt
        if (opt, vb, delay) not in values:
            vt = v.clone()
            part = vt[0, 256:stop].view(-1, 256, 8, 128).permute(2, 0, 1, 3)
            _, restored = encode(part, part, geo, STREAM_MENU[opt][1], 16, vb)
            part.copy_(restored)
            values[opt, vb, delay] = vt
        out.append(attn(keys[kb, delay], values[opt, vb, delay]) - dense)
    return torch.stack(out)


def main():
    path, data, folder = sys.argv[1:]
    root = Path(folder)
    torch.manual_seed(1234)
    tok = AutoTokenizer.from_pretrained(path)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    geos = torch.load(
        root.parent / "kl/metric_geo.pt", map_location="cuda", weights_only=True
    )
    raw = (ROOT / "candidates.json").read_bytes()
    rows = json.loads(raw)["rows"]
    digits = digit_ids(tok)
    wiki = tokens_from_file(
        Path(data) / "wikitext-validation.arrow", tok, 10 * 8192
    ).view(10, 8192)
    cases = [(i, x, None) for i, x in enumerate(wiki) if i >= 2]
    cases.extend(
        (i, torch.tensor(ids, device="cuda"), gold)
        for i, ids, gold in probes(root, tok, CAL)
    )
    report = {
        "table_sha256": hashlib.sha256(raw).hexdigest(),
        "wiki": [],
        "retrieval": [],
    }
    for i, ids, gold in cases:
        traces, g, meta = linearize(model, ids, digits, gold)
        shifts = []
        for layer, (tr, geo, row) in enumerate(zip(traces, geos, rows, strict=True)):
            e = deltas(tr, geo, row)
            shifts.append(g[:, layer] @ e.T)
        shift = torch.stack(shifts, 1)
        assert torch.isfinite(shift).all() and (shift[:, :, 0] == 0).all()
        kind = "wiki" if gold is None else "retrieval"
        # Fisher quadratic for predictive KL, signed logit shift for retrieval.
        scores = 0.5 * shift.square().mean(0) if gold is None else shift[0]
        report[kind].append(
            {
                "index": i,
                "length": len(ids),
                "hash": hashlib.sha256(str(ids.tolist()).encode()).hexdigest(),
                **meta,
                "scores": scores.cpu().tolist(),
            }
        )
        print(kind, i, meta, float(scores.abs().mean()), flush=True)
        del traces, g
    (root / "sensitivities.json").write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
