"""QC7 two-dimensional execution on a fixed cohort of 24 slots."""

from time import perf_counter
from types import SimpleNamespace

import torch
from nanovllm.utils.context import reset_context

from interleave import B, P, T
from interleave_chunk import Prefix

PLANS = {"tile": (4032, 14), "split": (2016, 28)}


class Unified:
    def __init__(self, engine):
        self.r = engine.model_runner
        self.model = self.r.model.model
        self.g = self.r.graph_vars
        assert self.r.graph_bs == [B] and len(self.model.layers) == 28
        self.pos = torch.arange(P, device="cuda")
        self.temps = torch.ones(B, device="cuda")
        self.layers = list(self.model.layers)
        self.stages = [Prefix("cuda") for _ in self.layers]
        for i, layer in enumerate(self.layers):
            a = layer.self_attn.attn

            def forward(q, k, v, i=i, w=a.window):
                return self.stages[i](w, q, k, v, self.ctx)

            a.forward = forward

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

    def chunk(self, slot, begin, n, depth):
        end = begin + n
        self.r.metric_slots[0] = slot
        cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
        self.ctx = SimpleNamespace(
            max_seqlen_k=end,
            cu_seqlens_q=cu,
            cu_seqlens_k=torch.tensor([0, end], dtype=torch.int32, device="cuda"),
        )
        ids = self.data[slot, begin:end]
        positions = self.pos[begin:end]
        h = self.model.embed_tokens(ids)
        residual = None
        for index, block in enumerate(self.layers, 1):
            h, residual = block(positions, h, residual)
            if index % depth == 0 and index < len(self.layers):
                self.decode()
        if end == P:
            hidden = self.model.norm(h[-1:], residual[-1:])[0]
            self.emit(hidden, [slot])
        self.decode()

    @torch.inference_mode()
    def run(self, data, plan, teacher=None, on_tokens=None):
        reset_context()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.start = perf_counter()
        self.on_tokens = on_tokens
        self.teacher = teacher
        self.times = [[] for _ in range(B)]
        self.outputs = [[] for _ in range(B)]
        self.active = []
        self.data = data.cuda()
        self.tokens = torch.zeros(B, device="cuda", dtype=torch.long)
        self.lengths = torch.zeros(B, device="cuda", dtype=torch.int32)
        n, depth = PLANS[plan]
        for i in range(B):
            for j in range(0, P, n):
                self.chunk(i, j, n, depth)
        while self.active:
            self.decode()
        elapsed = perf_counter() - self.start
        assert all(len(x) == T for x in self.outputs)
        return {
            "times_ms": self.times,
            "seconds": elapsed,
            "peak": torch.cuda.max_memory_allocated(),
        }
