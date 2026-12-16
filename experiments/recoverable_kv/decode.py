"""Full model replay on a dense prefill and a mutable, uncompressed last page."""

import json
import statistics
from time import perf_counter

import torch
import triton
import triton.language as tl
from cache import Geometry
from depth import (
    MENU,
    PAGE,
    START,
    STEPS,
    N,
    choose,
    digest,
    flash,
    pack,
    pooled,
    setup,
)
from kernels import Reader
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


@triton.jit
def _write(
    K, V, Keys, Values, Offsets, Position, Pages: tl.constexpr, PACKED: tl.constexpr
):
    batch = tl.program_id(0)
    pos = tl.load(Position)
    x = tl.arange(0, 1024)
    tl.store(
        Keys + (batch * Pages * 256 + pos) * 1024 + x, tl.load(K + batch * 1024 + x)
    )
    if PACKED:
        offset = tl.load(Offsets + (batch * 8 + x // 128) * Pages + Pages - 1)
        dst = offset + (pos % 256) * 128 + x % 128
    else:
        dst = (batch * Pages * 256 + pos) * 1024 + x
    tl.store(Values + dst, tl.load(V + batch * 1024 + x))


class Decode:
    def __init__(self, model, prefix, geos, plan):
        self.model = model
        self.position = torch.tensor([START], device="cuda", dtype=torch.int32)
        self.token = torch.zeros((1, 1), device="cuda", dtype=torch.long)
        self.length = self.position + 1
        self.table = torch.arange(N // PAGE, device="cuda", dtype=torch.int32)[None]
        self.rotary = model.model.rotary_emb(
            model.model.embed_tokens(self.token), torch.arange(N, device="cuda")[None]
        )
        self.caches = []
        self.bytes = self.workspace = 0
        for (k, v), geo, index in zip(prefix, geos, plan, strict=True):
            base, rank, budget = MENU[index]
            keys, values = torch.zeros_like(k), torch.zeros_like(v)
            keys[:START].copy_(k[:START])
            values[:START].copy_(v[:START])
            if rank:
                c = pack(keys, values, geo, base, rank)
                reader = Reader(
                    c,
                    torch.empty((1, 16, 128), device="cuda", dtype=k.dtype),
                    self.length,
                    budget,
                    0.0,
                    mode="mass",
                )
                self.bytes += c.memory()["persistent_cache_bytes"]
                self.workspace += reader.workspace_bytes()
                self.caches.append((c.k, c.payload, c.offsets, reader))
            else:
                self.bytes += keys.numel() * 4
                self.caches.append((keys, values, None, None))
        for _ in range(3):
            self.step()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = self.step()

    def step(self):
        b = self.token.size(0)
        x = self.model.model.embed_tokens(self.token)
        cos, sin = (t.index_select(1, self.position) for t in self.rotary)
        self.length.copy_(self.position).add_(1)
        for layer, (keys, values, offsets, reader) in zip(
            self.model.model.layers, self.caches
        ):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            q = a.q_norm(a.q_proj(h).view(b, 1, 16, 128)).transpose(1, 2)
            k = a.k_norm(a.k_proj(h).view(b, 1, 8, 128)).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            v = a.v_proj(h)
            _write[(b,)](
                k,
                v,
                keys,
                values,
                offsets,
                self.position,
                self.table.size(1),
                reader is not None,
            )
            if reader is None:
                o = flash(q[:, :, 0], keys, values, self.length, self.table)
            else:
                reader.q = q[:, :, 0]
                o = reader.run().to(x.dtype)
            if hasattr(self, "intervene"):
                o = self.intervene(a.layer_idx, q[:, :, 0], o)
            x = x + a.o_proj(o.reshape(b, 1, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        logits = self.model.lm_head(self.model.model.norm(x))[:, 0]
        self.token.copy_(logits.argmax(-1, keepdim=True))
        self.position.add_(1)
        return logits

    def run(self, ids, teacher=False):
        self.position.fill_(START)
        self.token.copy_(ids[START : START + 1].view(1, 1))
        if teacher:
            logits = torch.empty(
                (STEPS, self.logits.numel()), device="cuda", dtype=self.logits.dtype
            )
        for i in range(STEPS):
            if teacher:
                self.token.copy_(ids[START + i : START + i + 1].view(1, 1))
            self.graph.replay()
            if teacher:
                logits[i].copy_(self.logits[0])
        if teacher:
            return logits.float()


def compare(engines, ids, ref):
    scores = {}
    targets = ids[START + 1 :]
    for name, engine in engines.items():
        logits = engine.run(ids, True)
        if name == "dense":
            dense = logits
            agreement = (ref.argmax(-1) == dense.argmax(-1)).float().mean().item()
            if agreement < 0.9:
                raise AssertionError(agreement)
        nll = torch.nn.functional.cross_entropy(logits, targets)
        scores[name] = {
            "nll": nll.item(),
            "ppl": nll.exp().item(),
            "agreement": (dense.argmax(-1) == logits.argmax(-1)).float().mean().item(),
            "hf_agreement": (ref.argmax(-1) == logits.argmax(-1)).float().mean().item(),
            "kv_bytes": engine.bytes,
            "workspace": engine.workspace,
            "tps": [],
        }
        engine.run(ids)
        engine.run(ids)
    for rep in range(6):
        names = list(engines)
        for name in names[rep % len(names) :] + names[: rep % len(names)]:
            torch.cuda.synchronize()
            start = perf_counter()
            engines[name].run(ids)
            torch.cuda.synchronize()
            scores[name]["tps"].append(STEPS / (perf_counter() - start))
    for values in scores.values():
        values["median_tps"] = statistics.median(values["tps"])
    return scores


@torch.inference_mode()
def main():
    args, model, read = setup(decode=True)
    out = args.out
    validation = json.loads((out / "validation.json").read_text())
    geos = [Geometry(**g) for g in torch.load(out / "geo.pt", weights_only=True)]
    rows = validation["rows"]
    plan = choose(rows)
    plans = {"dense": [0] * 28, "adaptive": plan, "uniform64": [3] * 28}
    if args.replicate:
        plans["pooled"] = pooled(rows)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "plans": plans,
        "tests": [],
    }
    print(plans, flush=True)
    # Skip the test prefixes previously inspected during routing experiments.
    skip = 2 * N + (2 * (N + 1) if args.replicate else 0)
    ids = read("test", skip + 2 * (N + 1))[skip:]
    for block in ids.split(N + 1):
        prefill = model.model(block[None, :START], use_cache=True)
        prefix = []
        for layer in prefill.past_key_values.layers:
            pair = []
            for tensor in (layer.keys, layer.values):
                padded = torch.zeros(N, 8, 128, device="cuda", dtype=tensor.dtype)
                padded[:START].copy_(tensor[0].transpose(0, 1))
                pair.append(padded)
            prefix.append(pair)
        del prefill
        ref = (
            model(block[None, :N], use_cache=False, logits_to_keep=STEPS)
            .logits[0]
            .float()
        )
        engines = {
            name: Decode(model, prefix, geos, indices)
            for name, indices in plans.items()
        }
        scores = compare(engines, block, ref)
        print(scores, flush=True)
        report["tests"].append({"hash": digest(block), "scores": scores})
        del engines, prefix
    (out / ("replication.json" if args.replicate else "decode.json")).write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
