"""Stream token IDs from one fixed batch of QC7 requests."""

from pathlib import Path
from tempfile import TemporaryDirectory

from nanovllm import SamplingParams

from execution_bench import setup
from interleave import PLANS, B, Interleaved, P, T
from interleave_chunk import install
from interleave_report import ROOT, choose, summarize


class InteractiveQC7:
    def __init__(self, gap_ms, ttft95_ms, measurements: Path = ROOT):
        self.name = choose(summarize(measurements), gap_ms, ttft95_ms)
        if self.name is None:
            raise ValueError("No measured schedule meets both latency limits")
        with TemporaryDirectory() as tmp:
            self.engine = setup("qc7", B, 2, Path(tmp))
        if PLANS[self.name][2] < P:
            install(self.engine)
        self.busy = False

    def stream(self, prompts):
        """Yield lists of (zero-based request index, token ID) after each step."""
        if self.busy:
            raise RuntimeError("Already serving a cohort")
        if len(prompts) != B or any(
            not isinstance(row, list) or len(row) != P for row in prompts
        ):
            raise ValueError("Expected 24 lists of 8064 token IDs")
        llm = self.engine
        self.busy = True
        try:
            llm.scheduler = Interleaved(llm.metric_config, self.name)
            for row in prompts:
                llm.add_request(row, SamplingParams(max_tokens=T, ignore_eos=True))
            requests = list(llm.scheduler.waiting)
            sent = [0] * B
            while not llm.is_finished():
                llm.step()
                batch = []
                for i, s in enumerate(requests):
                    if s.num_completion_tokens != sent[i]:
                        sent[i] += 1
                        batch.append((i, s.last_token))
                if batch:
                    yield batch
        finally:
            # A consumer may close the generator halfway through a prompt.
            for m in llm.model_runner.model.modules():
                if hasattr(m, "prefix_stage"):
                    m.prefix_stage.end = 0
            self.busy = False
