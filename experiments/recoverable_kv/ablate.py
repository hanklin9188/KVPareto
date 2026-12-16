"""Offline diagnostics. The label oracle requires dense V and cannot run online."""
import argparse
import json
from pathlib import Path

import torch
from routing import load, prepare, score, MetricHead, Reader
from cache import Geometry


@torch.no_grad()
def ablate(path, layer):
    traces, weight = load(path / f"test-{layer}.pt")
    saved = torch.load(path / f"head-{layer}.pt", weights_only=True)
    geo = Geometry(**saved["geometry"])
    head = MetricHead(128, 32).cuda()
    head.load_state_dict(saved["head"])
    records = []
    for t in traces:
        cache, features, ref, gain, mass, mask = prepare(t, geo, head, weight)
        q, lengths = t["q"], t["lengths"]
        dense = ref.flatten(1) @ weight.T
        static = features.sum(-1).repeat_interleave(2, 0)
        priorities = dict(static=mass.square()*static, trained=score(head, q, features, mass),
                          mass=mass, label=gain)
        for budget in (1, 4):
            reader = Reader(cache, q, lengths, budget, 0., mode="mass")
            reader.run()
            errors = {}
            for name, value in priorities.items():
                selected = value.masked_fill(~mask, -torch.inf).topk(budget).indices
                # Use exact page corrections for these offline rankings.
                idx = selected.permute(1, 0, 2)
                b, h, d = q.shape
                keys = t["k"].float().repeat_interleave(2, 1)
                logits = torch.einsum("bhd,nhd->bhn", q.float(), keys) / d**.5
                logits.masked_fill_(torch.arange(len(keys), device="cuda")[None,None] >= lengths[:,None,None], -torch.inf)
                prob = logits.softmax(-1).view(b, h, cache.pages, -1)
                offsets = cache.offsets.view(cache.heads, -1).repeat_interleave(2, 0)
                start = offsets[torch.arange(h, device="cuda")[:, None, None], idx]
                ids = start[..., None] + torch.arange(256 * 64, device="cuda")
                codes = cache.payload[ids].view(h,b,budget,256,64)[...,16:].float()
                weights = prob.gather(2, selected[...,None].expand(-1,-1,-1,256))
                z = torch.einsum("bhps,hbpsr->bhr", weights, codes)
                delta = torch.einsum("bhr,hrd->bhd", z, geo.decoder[:,16:].repeat_interleave(2,0))
                base = Reader(cache, q, lengths, 0, 0.).run()
                if name == "mass":
                    torch.testing.assert_close(base + delta, reader.output, atol=1e-4, rtol=1e-4)
                error = (base + delta - ref).flatten(1) @ weight.T
                errors[name] = error.square().sum().item()
            records.append(dict(budget=budget, energy=dense.square().sum().item(), errors=errors))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    result = {layer: ablate(args.data, layer) for layer in (14, 27)}
    for layer, rows in result.items():
        for budget in (1, 4):
            subset = [r for r in rows if r["budget"] == budget]
            print(layer, budget, {k: 100*(sum(r["errors"][k] for r in subset) /
                  sum(r["energy"] for r in subset))**.5 for k in rows[0]["errors"]})
    Path(__file__).with_name("ablation.json").write_text(json.dumps(result, indent=2) + "\n")
