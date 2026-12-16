"""Serve one exact 8K cohort from a verified local profile."""

import tempfile
from pathlib import Path

from execution_select import read


def resolve(root, profile):
    report = read(root / "summary.json")
    key = read(root / "choices.json")[profile]
    if key is None or report["choices"][profile] != key:
        raise ValueError("No verified plan for this profile")
    checks = read(root / "verification.json")[key]
    if not all(checks[k]["pass"] for k in ("validation", "test")):
        raise ValueError("Selected graph failed native verification")
    return report["grid"][key]


class Cohort:
    """One engine per process. Only fixed 8064+128 workloads have been measured."""

    def __init__(self, root: Path, profile: str):
        from execution_bench import setup

        row = resolve(root, profile)
        self.batch = row["b"]
        with tempfile.TemporaryDirectory() as tmp:
            self.engine = setup(row["mode"], self.batch, row["w"], Path(tmp))

    def generate(self, prompts):
        from nanovllm import SamplingParams

        if len(prompts) != self.batch or any(
            len(p) != 8064 or not isinstance(p, list) for p in prompts
        ):
            raise ValueError(f"Expected {self.batch} token lists of length 8064")
        self.engine.scheduler.block_manager.hash_to_block_id.clear()
        return self.engine.generate(
            prompts, SamplingParams(max_tokens=128, ignore_eos=True), use_tqdm=False
        )
