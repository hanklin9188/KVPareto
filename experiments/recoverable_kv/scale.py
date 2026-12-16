"""Independent batched prefixes, common decode position, same plan as depth.py."""

import gc
import json
import statistics
from time import perf_counter

import torch
from cache import Geometry, PackedCache
from decode import Decode
from depth import MENU, PAGE, STEPS, choose, digest, setup
from kernels import Reader


def batch_pack(k, v, geo, base, rank):
    b, n, h, d = v.shape
    p = n // PAGE
    pages = v.view(b, p, PAGE, h, d).permute(0, 3, 1, 2, 4)
    means = pages.float().mean(-2)
    middle = pages[:, :, 1:-1].float()
    codes = (
        torch.einsum(
            "bhptd,hdr->bhptr",
            middle - means[:, :, 1:-1, None, :],
            geo.encoder[:, :, :rank],
        )
        .to(v.dtype)
        .contiguous()
    )
    edge = PAGE * d
    stride = 2 * edge + (p - 2) * PAGE * rank
    payload = torch.cat(
        (pages[:, :, 0].flatten(2), codes.flatten(2), pages[:, :, -1].flatten(2)), 2
    ).flatten()
    ranks = torch.full((b, h, p), rank, dtype=torch.int32, device=v.device)
    ranks[:, :, [0, -1]] = 0
    offsets = torch.arange(p, device=v.device) * PAGE * rank + edge - PAGE * rank
    offsets[0] = 0
    offsets = offsets + torch.arange(b * h, device=v.device)[:, None] * stride
    decoder = geo.decoder[:, :rank].contiguous()

    def errors(r):
        err = torch.zeros_like(ranks, dtype=torch.float32)
        reconstruction = torch.einsum(
            "bhptr,hrd->bhptd", codes[..., :r].float(), decoder[:, :r]
        )
        diff = middle - (reconstruction + means[:, :, 1:-1, None, :])
        err[:, :, 1:-1] = diff.norm(dim=-1).amax(-1) * 1.0001 + 1e-6
        return err

    return PackedCache(
        k.view(b, p, PAGE, h, d),
        payload,
        offsets.flatten(),
        ranks.flatten(),
        decoder,
        means.contiguous(),
        errors(base).flatten(),
        errors(rank).flatten(),
        n,
        h,
        d,
        p,
        PAGE,
        base,
        rank,
    )


def build(model, ids, geos, plan):
    b, n = ids.shape[0], ids.shape[1] - 1
    start = n - STEPS
    # Stage prefill on CPU to avoid retaining three copies of a long prefix.
    prefix = []
    for row in ids:
        result = model.model(row[None, :start], use_cache=True)
        prefix.append(
            [
                (c.keys[0].transpose(0, 1).cpu(), c.values[0].transpose(0, 1).cpu())
                for c in result.past_key_values.layers
            ]
        )
        del result
    dense, adaptive = [], []
    for i, opt in enumerate(plan):
        k, v = [
            torch.zeros(b, n, 8, 128, device="cuda", dtype=torch.bfloat16)
            for _ in range(2)
        ]
        for j in range(b):
            k[j, :start].copy_(prefix[j][i][0])
            v[j, :start].copy_(prefix[j][i][1])
        dense.append((k, v))
        base, rank, _ = MENU[opt]
        adaptive.append(batch_pack(k, v, geos[i], base, rank) if rank else (k, v))
    return dense, adaptive


class BatchDecode(Decode):
    def __init__(self, model, caches, plan, b, n, fused=False, refine_only=False, routes=None):
        self.model = model
        self.position = torch.tensor([n - STEPS], device="cuda", dtype=torch.int32)
        self.token = torch.zeros((b, 1), device="cuda", dtype=torch.long)
        self.length = torch.full((b,), n, device="cuda", dtype=torch.int32)
        self.table = torch.arange(b * n // PAGE, device="cuda", dtype=torch.int32).view(
            b, -1
        )
        self.rotary = model.model.rotary_emb(
            model.model.embed_tokens(self.token[:1]),
            torch.arange(n, device="cuda")[None],
        )
        self.caches = []
        self.bytes = self.workspace = 0
        for i, (c, idx) in enumerate(zip(caches, plan, strict=True)):
            if isinstance(c, tuple):
                k, v = c
                self.caches.append((k, v, None, None))
                self.bytes += k.numel() * 4
            else:
                budget = MENU[idx][2]
                route = routes.get(i) if routes else None
                if route is not None:
                    self.bytes += sum(x.numel()*x.element_size() for x in route)
                reader = Reader(
                    c,
                    torch.empty(b, 16, 128, device="cuda", dtype=c.k.dtype),
                    self.length,
                    budget,
                    0.0,
                    mode="utility" if route is not None else "mass", routing=route,
                    fused=fused and (not refine_only or budget > 0),
                )
                self.bytes += c.memory()["persistent_cache_bytes"]
                self.workspace += reader.workspace_bytes()
                self.caches.append((c.k, c.payload, c.offsets, reader))
        for _ in range(3):
            self.step()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = self.step()

    def generate(self, ids, teacher=False):
        start = ids.shape[1] - 1 - STEPS
        self.position.fill_(start)
        self.token.copy_(ids[:, start : start + 1])
        if teacher:
            losses, top = [], []
        for i in range(STEPS):
            if teacher:
                self.token.copy_(ids[:, start + i : start + i + 1])
            self.graph.replay()
            if teacher:
                losses.append(
                    torch.nn.functional.cross_entropy(
                        self.logits.float(), ids[:, start + i + 1]
                    )
                )
                top.append(self.token.clone())
        if teacher:
            return torch.stack(losses), torch.cat(top, 1)


def trial(model, ids, geos, plan):
    b, n = ids.shape[0], ids.shape[1] - 1
    dense, adaptive = build(model, ids, geos, plan)
    engines = {
        "dense": BatchDecode(model, dense, plan, b, n),
        "split": BatchDecode(model, adaptive, plan, b, n),
        "refine": BatchDecode(model, adaptive, plan, b, n, True, True),
        "fused": BatchDecode(model, adaptive, plan, b, n, True),
    }
    scores = {}
    for name, engine in engines.items():
        losses, top = engine.generate(ids, True)
        if name == "dense":
            reference = top
        if name == "split":
            split_losses, split_top = losses, top
        scores[name] = {
            "kv_bytes": engine.bytes,
            "workspace": engine.workspace,
            "ppl": losses.mean().exp().item(),
            "agreement": (top == reference).float().mean().item(),
            "samples": [],
        }
        if name in ("refine", "fused"):
            scores[name]["split_agreement"] = (top == split_top).float().mean().item()
            scores[name]["max_nll_difference"] = (
                (losses - split_losses).abs().max().item()
            )
        engine.generate(ids)
    for rep in range(4):
        names = list(engines)
        for name in names[rep:] + names[:rep]:
            torch.cuda.synchronize()
            start = perf_counter()
            engines[name].generate(ids)
            torch.cuda.synchronize()
            scores[name]["samples"].append(b * STEPS / (perf_counter() - start))
    for item in scores.values():
        item["tps"] = statistics.median(item["samples"])
    return {"batch": b, "context": n, "digest": digest(ids), "scores": scores}


@torch.inference_mode()
def main():
    args, model, read = setup()
    out = args.out
    geos = [Geometry(**g) for g in torch.load(out / "geo.pt", weights_only=True)]
    plan = choose(json.loads((out / "validation.json").read_text())["rows"])
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "plan": plan,
        "trials": [],
    }
    skip = 50000
    data = read("test", skip + 4 * 16385)[skip:].view(4, 16385)
    for b, n in [(1, 8192), (4, 8192), (2, 16384), (4, 16384)]:
        result = trial(model, data[:b, : n + 1].contiguous(), geos, plan)
        report["trials"].append(result)
        print(
            b,
            n,
            {k: round(v["tps"], 2) for k, v in result["scores"].items()},
            flush=True,
        )
        (out / "scale.json").write_text(json.dumps(report, indent=2))
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
