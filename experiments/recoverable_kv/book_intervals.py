"""Paired book resampling of relative PPL changes on the fresh 16 books."""

import json
import math
import random
import sys
from pathlib import Path


def intervals(report):
    counts = report["counts"]
    n = len(counts)
    assert n == 16
    rng = random.Random(20261216)
    draws = [rng.choices(range(n), k=n) for _ in range(10000)]
    results = report["results"]
    losses = {name: list(map(sum, row["nll_512"])) for name, row in results.items()}
    for mode, baseline in [
        ("adaptive", "dense"),
        ("compact", "dense"),
        ("adaptive", "projected"),
        ("metric_full", "projected"),
    ]:
        delta = [a - b for a, b in zip(losses[mode], losses[baseline], strict=True)]
        samples = sorted(
            100 * math.expm1(sum(delta[i] for i in ix) / sum(counts[i] for i in ix))
            for ix in draws
        )
        change = 100 * math.expm1(sum(delta) / sum(counts))
        print(
            f"| {mode} | {baseline} | {change:+.4f}% | {samples[249]:+.4f}% | {samples[9749]:+.4f}% |"
        )


if __name__ == "__main__":
    intervals(json.loads(Path(sys.argv[1]).read_text()))
