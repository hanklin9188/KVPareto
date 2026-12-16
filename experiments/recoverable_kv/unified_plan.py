"""Profile complete prompt schedules, including packing and sampling."""

from time import perf_counter

import numpy as np

from portable_search import read
from unified_engine import PLANS, B, P


def profile(rows, name):
    n, d, kind = PLANS[name]
    count = (P // n) * ((28 + d - 1) // d)
    # After prompt zero, split schedules immediately replay the graph once.
    start = int(kind == "split")
    stop = start + count * (B - 1)
    gaps = np.array([np.diff(r["times_ms"][0])[start:stop] for r in rows[1:]])
    return gaps.reshape(3, B - 1, count)


def select(costs, active, slack, limit):
    def key(name):
        samples = costs[name][:, active - 1]
        late = max(0.0, samples[:, 0].max() - slack, samples.max() - limit)
        return late, float(np.median(samples.sum(1)))

    return min(costs, key=key)


class Replay:
    def __init__(self, trace):
        self.trace = trace
        self.idx = 0

    def choose(self, u):
        name = self.trace[self.idx]
        self.idx += 1
        if isinstance(name, list):
            self.cuts = name
            return 4032, 28, "balanced"
        return PLANS[name]


class Policy:
    def __init__(self, root, deadline_ms, allowed=None):
        self.limit = deadline_ms
        self.trace = []
        self.costs = {
            name: profile(read(root / f"{name}.json"), name)
            for name in (
                allowed
                or ["layer7", "layer14", "tile", "split", "mixed", "mixed4k", "pod"]
            )
        }

    def choose(self, u):
        if not u.active:
            name = "tile"
        else:
            age = 1000 * (perf_counter() - u.start) - min(u.last[i] for i in u.active)
            name = select(self.costs, len(u.active), self.limit - age, self.limit)
        self.trace.append(name)
        return PLANS[name]


def boundaries(samples, replay, deadline=100):
    """Minimax three gaps over 56 layer invocations, with four-gap fallback."""
    # Interpolate each observed 14-layer segment after subtracting replay cost.
    increments = np.repeat(np.maximum(0, samples - replay) / 14, 14, axis=1)
    prefix = np.pad(np.cumsum(increments, axis=1), ((0, 0), (1, 0)))
    i, j = np.triu_indices(55, 1)
    i, j = i + 1, j + 1
    score = (
        np.maximum.reduce(
            [
                prefix[:, i],
                prefix[:, j] - prefix[:, i],
                prefix[:, 56, None] - prefix[:, j],
            ]
        ).max(0)
        + replay
    )
    best = score.argmin()
    if score[best] > deadline:
        return [14, 28, 42, 56]
    return [int(i[best]), int(j[best]), 56]


class Balanced:
    def __init__(self, root):
        rows = read(root / "tile.json")
        gaps = profile(rows, "tile")
        replay = np.median([np.diff(r["times_ms"][0])[-20:] for r in rows[1:]])
        self.table = [boundaries(cost, replay, 97) for cost in gaps.transpose(1, 0, 2)]
        self.trace = []

    def choose(self, u):
        self.cuts = self.table[len(u.active) - 1] if u.active else [56]
        self.trace.append(self.cuts)
        return 4032, 28, "balanced"


def make_policy(name, root):
    if name == "balanced":
        return Balanced(root)
    if name.startswith("adaptive"):
        return Policy(root, int(name[8:]))
    if name not in PLANS:
        raise ValueError(f"Unknown schedule {name}")
    return None
