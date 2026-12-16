"""QC7 two-dimensional execution on a fixed cohort of 24 slots."""

from time import perf_counter
from types import SimpleNamespace

import torch
from flash_attn import flash_attn_varlen_func
from nanovllm.utils.context import reset_context

from interleave import B, P, T
from interleave_chunk import Prefix

PLANS = {
    "third": (2688, 28, "split"),
    "layer10": (P, 10, "split"),
    "layer14": (P, 14, "split"),
    "serial": (P, 28, "serial"),
    "layer7": (P, 7, "split"),
    "tile": (4032, 14, "split"),
    "split": (2016, 28, "split"),
    "mixed": (2016, 28, "mixed"),
    "mixed4k": (4032, 28, "mixed"),
    "pod": (2016, 28, "pod"),
}


class Unified:
    def __init__(self, engine):
        self.r = engine.model_runner
        self.model = self.r.model.model
        self.g = self.r.graph_vars
        assert self.r.graph_bs == [B] and len(self.model.layers) == 28
        self.pos = torch.arange(P, device="cuda")
        self.temps = torch.ones(B + 1, device="cuda")
        self.layers = list(self.model.layers)
        self.stages = [Prefix("cuda") for _ in self.layers]
        for i, layer in enumerate(self.layers):
            a = layer.self_attn.attn

            def forward(q, k, v, i=i, w=a.window):
                return self.attend(i, w, q, k, v)

            a.forward = forward

    def attend(self, i, w, q, k, v):
        n = self.n
        if self.kind == "pod" and self.combine and type(w).__name__ == "StreamWindow":
            from unified_pod import attention

            return attention(self, i, w, q, k, v)
        if n == P:
            w.seal(k[:n], v[:n], self.ctx.cu_seqlens_q, None)
            out = flash_attn_varlen_func(
                q[:n],
                k[:n],
                v[:n],
                self.ctx.cu_seqlens_q,
                self.ctx.cu_seqlens_k,
                n,
                n,
                causal=True,
            )
        else:
            out = self.stages[i](w, q[:n], k[:n], v[:n], self.ctx)
        if not self.combine:
            return out
        # Fixed graph rows are also physical KV slots. Mask inactive rows.
        decode = w.decode(q[n:], k[n:], v[n:], self.g["context_lens"])
        return torch.cat([out, decode])

    def prepare(self):
        g = self.g
        g["positions"].copy_((self.lengths - 1).clamp_min(0))
        g["context_lens"].copy_(self.lengths)
        g["input_ids"].copy_(self.tokens)

    def emit(self, hidden, slots):
        idx = torch.tensor(slots, device="cuda")
        logits = self.r.model.compute_logits(hidden)
        if self.teacher is None:
            ids = self.r.sampler(logits, self.temps[: len(slots)]).long()
        else:
            steps = [len(self.times[i]) for i in slots]
            lp = logits.float().log_softmax(-1).cpu()
            self.teacher(slots, steps, lp)
            ids = self.data[idx, [P + s for s in steps]]
        self.tokens[idx] = ids
        ids = ids.tolist()
        now = (perf_counter() - self.start) * 1000
        for i, t in zip(slots, ids, strict=True):
            self.times[i].append(now)
            self.outputs[i].append(t)
            self.last[i] = now
        if self.on_tokens is not None:
            self.on_tokens(list(zip(slots, ids, strict=True)))
        self.lengths[idx] = torch.where(
            self.lengths[idx] == 0, P + 1, self.lengths[idx] + 1
        )
        done = [i for i in slots if len(self.times[i]) == T]
        if done:
            self.lengths[done] = 0
        self.active = [i for i in range(B) if 0 < len(self.times[i]) < T]

    def decode(self):
        if not self.active:
            return
        self.prepare()
        self.r.graphs[B].replay()
        self.emit(self.g["outputs"][self.active], self.active)

    def chunk(self, slot, begin, n, depth, policy):
        self.n = n
        end = begin + n
        self.r.metric_slots[0] = slot
        cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
        self.ctx = SimpleNamespace(
            max_seqlen_k=end,
            cu_seqlens_q=cu,
            cu_seqlens_k=torch.tensor([0, end], dtype=torch.int32, device="cuda"),
        )
        self.combine = self.kind in ("mixed", "pod") and bool(self.active)
        ids = self.data[slot, begin:end]
        positions = self.pos[begin:end]
        if self.combine:
            self.prepare()
            ids = torch.cat([ids, self.tokens])
            positions = torch.cat([positions, self.g["positions"]])
        h = self.model.embed_tokens(ids)
        residual = None
        layer = 0
        while layer < 28:
            step = depth
            if self.kind == "balanced":
                cursor = (begin // n) * 28 + layer
                step = min(
                    28 - layer, next(c for c in policy.cuts if c > cursor) - cursor
                )
            for block in self.layers[layer : layer + step]:
                h, residual = block(positions, h, residual)
            layer += step
            if layer < 28:
                if self.combine:
                    raise ValueError("Mixed steps must complete the decode path")
                self.decode()
        if end == P or self.combine:
            start = n - 1 if end == P else n
            hidden = self.model.norm(h[start:], residual[start:])[0]
            slots = [slot] if end == P else []
            if self.combine:
                hidden = hidden[
                    ([0] if end == P else []) + [i + n - start for i in self.active]
                ]
                slots = slots + self.active
            self.emit(hidden, slots)
        if self.kind == "split" or (
            self.kind == "balanced" and (end // n) * 28 in policy.cuts
        ):
            self.decode()

    @torch.inference_mode()
    def run(self, data, plan, teacher=None, policy=None, on_tokens=None):
        reset_context()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.start = perf_counter()
        self.on_tokens = on_tokens
        self.teacher = teacher
        self.times = [[] for _ in range(B)]
        self.outputs = [[] for _ in range(B)]
        self.last = [0.0] * B
        self.active = []
        self.data = data.cuda()
        self.tokens = torch.zeros(B, device="cuda", dtype=torch.long)
        self.lengths = torch.zeros(B, device="cuda", dtype=torch.int32)
        for i in range(B):
            n, depth, self.kind = PLANS[plan] if policy is None else policy.choose(self)
            for j in range(0, P, n):
                self.chunk(i, j, n, depth, policy)
        while self.active:
            self.decode()
        elapsed = perf_counter() - self.start
        assert all(len(x) == T for x in self.outputs)
        return {
            "times_ms": self.times,
            "seconds": elapsed,
            "peak": torch.cuda.max_memory_allocated(),
        }
