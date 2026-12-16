"""Stream a fixed QC7 cohort using the offline goodput selection."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from execution_bench import setup
from unified_engine import B, P, Unified
from unified_plan import make_policy
from unified_report import ROOT, summarize


class UnifiedQC7:
    def __init__(self, measurements=ROOT):
        self.root = Path(measurements)
        self.name = summarize(self.root)["selected"]
        if self.name is None:
            raise ValueError(
                "No measured schedule meets quality, memory and gap limits"
            )
        with TemporaryDirectory() as tmp:
            self.engine = setup("qc7", B, 2, Path(tmp))
        self.runner = Unified(self.engine)
        self.busy = False

    def generate(self, prompts, on_tokens=None):
        """Send (slot, token ID) pairs to a synchronous callback on every step."""
        if self.busy:
            raise RuntimeError("Already serving a cohort")
        data = torch.as_tensor(prompts, dtype=torch.long)
        if data.shape != (B, P):
            raise ValueError("Expected 24 prompts of 8064 token IDs")
        self.busy = True
        try:
            self.runner.run(
                data,
                self.name,
                policy=make_policy(self.name, self.root),
                on_tokens=on_tokens,
            )
            return self.runner.outputs
        finally:
            self.runner.on_tokens = None
            for stage in self.runner.stages:
                stage.end = 0
            self.busy = False
