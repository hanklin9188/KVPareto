"""One in-flight prompt, sliced by 4,032 tokens and 14 layers, with graph decode."""

import torch

from nanovllm.utils.context import reset_context, set_context


class Interactive:
    def __init__(self, runner):
        self.runner = runner
        self.model = runner.model.model
        self.pending = None
        self.due = False
        capacity = runner.config.max_model_len
        self.positions = torch.arange(capacity, device="cuda")
        for layer in self.model.layers:
            layer.self_attn.attn.prefix = torch.empty(
                2, capacity, 8, 128, device="cuda", dtype=torch.bfloat16
            )

    @torch.inference_mode()
    def prefill(self, seq):
        """Return the first token only once all chunks and layers have completed."""
        if self.pending is None:
            self.pending = seq
            self.layer = self.begin = 0
            self.ids = torch.tensor(seq.token_ids, dtype=torch.long, device="cuda")
            self.mapping = None
            if not self.runner.config.metric_stream:
                blocks = torch.tensor(seq.block_table, device="cuda", dtype=torch.int32)
                offsets = torch.arange(256, device="cuda", dtype=torch.int32)
                self.mapping = (blocks[:, None] * 256 + offsets).flatten()[
                    : len(self.ids)
                ]
        n = len(self.ids)
        end = min(self.begin + 4032, n)
        if self.runner.config.metric_stream:
            self.runner.metric_slots[0] = seq.metric_slot
        if self.layer == 0:
            self.h = self.model.embed_tokens(self.ids[self.begin : end])
            self.residual = None
            self.cuq = torch.tensor(
                [0, end - self.begin], dtype=torch.int32, device="cuda"
            )
            self.cuk = torch.tensor([0, end], dtype=torch.int32, device="cuda")
        set_context(
            True, self.cuq, self.cuk, end - self.begin, end, slot_mapping=self.mapping
        )
        try:
            for i in range(self.layer, self.layer + 14):
                block = self.model.layers[i]
                block.self_attn.attn.final_chunk = end == n
                self.h, self.residual = block(
                    self.positions[self.begin : end], self.h, self.residual
                )
        finally:
            reset_context()
        self.due = True
        self.layer += 14
        if self.layer < 28:
            return None
        self.layer = 0
        self.begin = end
        if end < n:
            return None
        h = self.model.norm(self.h[-1:], self.residual[-1:])[0]
        logits = self.runner.model.compute_logits(h)
        token = self.runner.sampler(
            logits, torch.tensor([seq.temperature], device="cuda")
        ).tolist()
        self.h = self.residual = self.ids = self.pending = None
        return token

    def step(self, scheduler):
        # Keep the slot pinned. Temporarily exclude the unfinished request from decode.
        if self.due and len(scheduler.running) > int(self.pending is not None):
            if self.pending is not None:
                scheduler.running.remove(self.pending)
            try:
                seqs, prefill = scheduler.schedule(prefer_decode=True)
            finally:
                if self.pending is not None:
                    scheduler.running.append(self.pending)
        elif self.pending is not None:
            seqs, prefill = [self.pending], True
        else:
            seqs, prefill = scheduler.schedule(single_prefill=True)
        if prefill:
            tokens = self.prefill(seqs[0])
            if tokens is None:
                return [], 0
            count = seqs[0].num_scheduled_tokens
        else:
            self.due = False
            tokens = self.runner.call("run", seqs, False)
            count = -len(seqs)
        scheduler.postprocess(seqs, tokens, prefill)
        return [
            (s.seq_id, s.completion_token_ids) for s in seqs if s.is_finished
        ], count
