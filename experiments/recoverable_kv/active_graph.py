"""Opt-in QC7 execution. Compact input rows while KV stays at physical slots."""

from time import perf_counter

import torch
from nanovllm.utils.context import reset_context, set_context

from unified_engine import B, Unified

BUCKETS = (1, 4, 8, 16, 24)
MODES = ("fixed", "exit", "compact", "active")


def bucket(count):
    if not 1 <= count <= B:
        raise ValueError("Expected 1..24 live requests")
    return next(b for b in BUCKETS if count <= b)


class Active(Unified):
    @torch.inference_mode()
    def __init__(self, engine, modes=MODES):
        r = engine.model_runner
        g = r.graph_vars
        self.slots = torch.arange(B, device="cuda", dtype=torch.long)
        self.bank = {("fixed", B): r.graphs[B]}
        self.capture = {}
        windows = [m.self_attn.attn.window for m in r.model.model.layers]
        pool = None
        try:
            for mode in modes:
                if mode == "fixed":
                    continue
                if mode not in MODES:
                    raise ValueError(mode)
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                start = perf_counter()
                for w in windows:
                    w.decode_slots = (
                        self.slots if mode in ("compact", "active") else None
                    )
                    w.skip_empty = mode in ("exit", "active")
                g["context_lens"].zero_()
                for b in reversed(BUCKETS if mode != "exit" else (B,)):
                    set_context(False, context_lens=g["context_lens"][:b])
                    graph = torch.cuda.CUDAGraph()
                    args = g["input_ids"][:b], g["positions"][:b]
                    g["outputs"][:b].copy_(r.model(*args))
                    # Replays are serialized on one stream. Only the current output is live.
                    with torch.cuda.graph(graph, pool=pool):
                        g["outputs"][:b].copy_(r.model(*args))
                    pool = graph.pool()
                    self.bank[mode, b] = graph
                torch.cuda.synchronize()
                self.capture[mode] = [
                    perf_counter() - start,
                    torch.cuda.memory_allocated() - before,
                ]
        finally:
            reset_context()
            for w in windows:
                w.decode_slots = None
                w.skip_empty = False
        super().__init__(engine)
        self.mode = "fixed"

    def decode(self):
        if not self.active:
            return
        if self.mode in ("fixed", "exit"):
            self.prepare()
            self.bank[self.mode, B].replay()
            hidden = self.g["outputs"][self.active]
        else:
            n = len(self.active)
            b = bucket(n)
            rows = self.slots[:n]
            rows.copy_(torch.tensor(self.active, device="cuda", dtype=torch.long))
            lens = self.g["context_lens"][:b]
            lens.zero_()
            torch.index_select(self.lengths, 0, rows, out=lens[:n])
            self.g["positions"][:b].copy_((lens - 1).clamp_min(0))
            torch.index_select(self.tokens, 0, rows, out=self.g["input_ids"][:n])
            self.bank[self.mode, b].replay()
            hidden = self.g["outputs"][:n]
        self.emit(hidden, self.active)
