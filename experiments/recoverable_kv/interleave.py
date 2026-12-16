"""Fixed QC7 cohorts. Decode on stable slots between complete or partial prefills."""

from nanovllm.engine.scheduler import Scheduler

B, P, T = 24, 8064, 128
# wave width, chunks per decode opportunity, prompt chunk size
PLANS = {
    "serial": (2, 0, P),
    "two_waves": (2, 2, P),
    "wave": (2, 1, P),
    "single": (1, 1, P),
    "half": (1, 1, P // 2),
    "quarter": (1, 1, P // 4),
    "eighth": (1, 1, P // 8),
}


class Interleaved(Scheduler):
    def __init__(self, config, name):
        super().__init__(config)
        self.width, self.every, self.chunk = PLANS[name]
        self.pending = 0
        if not self.stream or config.max_num_seqs != B:
            raise ValueError("Expected QC7 batch 24")

    def schedule(self):
        due = self.every > 0 and self.pending >= self.every and self.running
        if self.waiting:
            first = self.waiting[0]
            if (
                first.num_prompt_tokens != P
                or first.max_tokens != T
                or not first.ignore_eos
            ):
                raise ValueError("Expected fixed 8064+128 prompts")
            self.max_num_batched_tokens = (
                min(self.chunk, P - first.num_cached_tokens) * self.width
            )
        seqs, prefill = super().schedule(prefer_decode=bool(due))
        if prefill:
            self.pending += 1
        else:
            self.pending = 0
        return seqs, prefill
