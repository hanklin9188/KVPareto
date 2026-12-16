"""Train a query-conditioned metric and replay the packed reader on held-out traces."""
import argparse
import json
import sys
from pathlib import Path

import torch
from flash_attn import flash_attn_with_kvcache
from benchmark import timing
from cache import fit_geometry, pack_cache
from kernels import Reader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "metric_head"))
from metric import MetricHead


def load(path):
    traces, weight = torch.load(path, weights_only=True)
    return [{k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in t.items()}
            for t in traces], weight.cuda().float()


@torch.no_grad()
def prepare(t, geo, head, weight):
    k, v, q, lengths = (t[x] for x in ("k", "v", "q", "lengths"))
    cache = pack_cache(k, v, geo, page_size=256, force_rank=64, dense_edges=True)
    b, h, d = q.shape
    p, s, g = cache.pages, cache.page_size, h // cache.heads
    assert len(v) == p * s and lengths.min() > (p - 1) * s
    # Reconstruct exactly the additional 48 directions available on refinement.
    offsets = cache.offsets.view(cache.heads, p)[:, 1:-1]
    indices = offsets[:, :, None] + torch.arange(s * 64, device="cuda")
    codes = cache.payload[indices].float().view(cache.heads, p - 2, s, 64)
    delta = torch.zeros(cache.heads, p, s, d, device="cuda")
    delta[:, 1:-1] = torch.einsum("kpsr,krd->kpsd", codes[..., 16:], geo.decoder[:, 16:])
    # Average the quadratic form over tokens, avoiding signed cancellation.
    a = (delta @ head.basis.T).square().mean(2)
    floor = head.eps * delta.square().sum(-1).mean(2, keepdim=True)
    features = torch.cat((a, floor), -1).contiguous()
    scores = torch.einsum("bhd,nhd->bhn", q.float(), k.float().repeat_interleave(g, 1)) / d**0.5
    scores.masked_fill_(torch.arange(len(v), device="cuda")[None, None] >= lengths[:, None, None], -torch.inf)
    prob = scores.softmax(-1)
    original = torch.einsum("bhn,nhd->bhd", prob, v.float().repeat_interleave(g, 1))
    prob = prob.view(b, h, p, s)
    mass = prob.sum(-1)
    update = torch.einsum("bhps,hpsd->bhpd", prob, delta.repeat_interleave(g, 0))
    gram = weight.T @ weight
    blocks = torch.stack([gram[i*d:(i+1)*d, i*d:(i+1)*d] for i in range(h)])
    base = Reader(cache, q, lengths, 0, 0.).run()
    error = original - base
    # Isolated reduction in squared W_o-projected head error, before other corrections.
    gain = (update * torch.einsum("bhpd,hde->bhpe", 2 * error[:, :, None] - update, blocks)).sum(-1)
    eligible = ((cache.errors > cache.fine_errors) & (cache.ranks > 16)).view(-1, p)
    eligible = eligible.repeat_interleave(g, 0)[None].expand(b, h, p)
    return cache, features, original, gain, mass, eligible


def score(head, q, features, mass):
    coeff = head.coeff(q.float()).square()
    f = features.repeat_interleave(q.shape[1] // features.shape[0], 0)
    return mass.square() * (torch.einsum("bhr,hpr->bhp", coeff, f[..., :-1]) + f[..., -1])


def train(traces, geo, head, weight):
    examples = []
    for t in traces:
        _, f, _, gain, mass, mask = prepare(t, geo, head, weight)
        target = gain.clamp_min(0) * mask
        labels = target / target.sum(-1, keepdim=True).clamp_min(1e-20)
        examples.append((t["q"], f, mass, mask, labels))
    opt = torch.optim.AdamW(head.coeff.parameters(), lr=0.002)
    losses = []
    for _ in range(60):
        for q, f, mass, mask, labels in examples:
            pred = score(head, q, f, mass) * mask
            logp = (pred / pred.sum(-1, keepdim=True).clamp_min(1e-20)).clamp_min(1e-20).log()
            loss = -(labels * logp).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
    return torch.stack(losses).view(-1, len(examples)).mean(1).tolist()


@torch.no_grad()
def evaluate(t, geo, head, weight, flush):
    cache, features, original, gain, mass, mask = prepare(t, geo, head, weight)
    q, lengths = t["q"], t["lengths"]
    routing = (head.coeff.weight, features)
    dense = original.flatten(1) @ weight.T
    metric = score(head, q, features, mass).masked_fill(~mask, -1)
    records = []
    table = torch.arange(cache.pages, device="cuda", dtype=torch.int32)[None]
    values = t["v"].view_as(cache.k)
    query, length = q[-1:].clone(), lengths[-1:].clone()

    def flash():
        return flash_attn_with_kvcache(query[:, None], cache.k, values, cache_seqlens=length,
                                      block_table=table, causal=True)

    torch.testing.assert_close(flash()[:, 0].float(), original[-1:], atol=.02, rtol=.02)
    flash_us = measure(flash, flush)
    for budget in (0, 1, 4):
        for mode in (("bound", "mass", "metric") if budget else ("bound",)):
            reader = Reader(cache, q, lengths, budget, 0., mode=mode, routing=routing)
            out = reader.run()
            assert (reader.counts == budget).all()
            assert ((out - original).norm(dim=-1).flatten() <= reader.bounds + .001).all()
            if mode == "metric":
                expected = metric.topk(budget).indices.reshape(-1, budget)
                assert torch.equal(reader.queue, expected), (reader.queue != expected).sum()
            err = (out - original).flatten(1) @ weight.T
            single = Reader(cache, query, length, budget, 0., mode=mode, routing=routing)
            single.run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                single.run()
            for i in (0, 61, 127):
                query.copy_(q[i:i+1])
                length.copy_(lengths[i:i+1])
                graph.replay()
                torch.testing.assert_close(single.output[0], out[i], atol=1e-5, rtol=1e-5)
            us = measure(single.run, flush)
            selected = reader.queue.view(*gain.shape[:2], budget).long()
            records.append(dict(mode=mode, budget=budget, relative_error=(err.norm()/dense.norm()).item(),
                                squared_error=err.square().sum().item(), dense_energy=dense.square().sum().item(),
                                selected_gain=gain.gather(-1, selected).sum().item(),
                                workspace=single.workspace_bytes(), us=us))
    return dict(memory=cache.memory(), extra_bytes=sum(x.numel()*x.element_size() for x in routing),
                flash_us=flash_us, records=records)


def measure(fn, flush):
    stats = timing(fn, flush, repeats=5, iterations=100)
    return {key: [v["gpu_timeline_us"] for v in stats[key]["samples"]]
            for key in ("graph_hot", "graph_flushed")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    args = p.parse_args()
    torch.manual_seed(42)
    flush = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)
    results = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, layers={})
    for layer in (14, 27):
        train_set, weight = load(args.data / f"train-{layer}.pt")
        test_set, test_weight = load(args.data / f"test-{layer}.pt")
        assert torch.equal(weight, test_weight)
        hashes = [t["token_sha256"] for t in train_set + test_set]
        assert len(set(hashes)) == len(hashes)
        calib = train_set[0]
        geo = fit_geometry(calib["k"], calib["v"], calib["q"], calib["lengths"], weight)
        head = MetricHead(128, 32).cuda()
        # Freeze the shared directions using output projection sensitivity.
        w = weight.reshape(-1, 128)
        with torch.no_grad():
            head.basis.copy_(torch.linalg.eigh(w.T @ w).eigenvectors[:, -32:].T)
        head.basis.requires_grad_(False)
        losses = train(train_set[1:], geo, head, weight)
        print(layer, losses[0], losses[-1], flush=True)
        torch.save(dict(head=head.state_dict(), geometry=vars(geo)), args.data / f"head-{layer}.pt")
        results["layers"][layer] = dict(hashes=hashes, loss=losses,
            tests=[evaluate(t, geo, head, weight, flush) for t in test_set])
    Path(__file__).with_name("routing_results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
