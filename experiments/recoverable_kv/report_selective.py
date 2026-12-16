"""Verify frozen layout, paired quality checks and payload bytes."""

import json
import sys
from pathlib import Path

import numpy as np

from selective_plan import select


def gate(ppl_delta, kl_delta, losses):
    return bool(ppl_delta <= 0.005 and kl_delta <= 0.0005 and losses == 0)


def summarize(root):
    def read(name):
        return json.loads((root / f"{name}.json").read_text())

    grid = read("grid")
    plans = read("plans")
    assert plans == select(grid)
    blocks = read("windows")
    probes = read("retrieval")
    assert len(blocks) == len({x["hash"] for x in blocks}) == 16
    assert len(grid["blocks"]) == 4
    assert [x["index"] for x in probes] == list(range(104, 136))
    assert len({x["hash"] for x in probes}) == 32
    previous = json.loads(
        (Path(__file__).parent / "results/hash/windows.json").read_text()
    )
    assert not {x["hash"] for x in blocks} & {x["hash"] for x in previous}
    base = json.loads(
        (Path(__file__).parent / "results/full/compact/allocation.json").read_text()
    )
    assert grid["compact"] == [
        [256, *x]
        for x in zip(
            base["key_bits"], base["value_bits"], base["delay_pages"], strict=True
        )
    ]
    correct = lambda name: np.array([x["answers"][name] == x["gold"] for x in probes])
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, len(blocks), (20000, len(blocks)))

    def values(name, key):
        return np.array([x["modes"][name][key] for x in blocks])

    ref = np.log(values("compact", "ppl"))
    result = {}
    for name in ["dense", *plans["plans"]]:
        ppl = np.log(values(name, "ppl"))
        delta = ppl - ref
        kl = values(name, "kl")
        dk = kl - values("compact", "kl")
        hits = correct(name)
        lost = int((correct("compact") & ~hits).sum())
        size = values(name, "bytes")
        assert np.all(size == size[0])
        row = {
            "MiB": size.mean() / 2**20,
            "ppl": np.exp(ppl.mean()),
            "kl": kl.mean(),
            "hits": int(hits.sum()),
            "lost": lost,
            "gained": int((~correct("compact") & hits).sum()),
            "ppl_change_pct": 100 * np.expm1(delta.mean()),
            "kl_increase": dk.mean(),
            "ppl_change_ci95_pct": (
                100 * np.expm1(np.quantile(delta[idx].mean(1), [0.025, 0.975]))
            ).tolist(),
            "kl_increase_ci95": np.quantile(dk[idx].mean(1), [0.025, 0.975]).tolist(),
        }
        if name.startswith("select"):
            plan = plans["plans"][name]
            removed = sum((30 - delay) * (256 - n) for n, _, _, delay in plan)
            assert removed >= 8192 * 28 * int(name[-1]) / 100
            diff = 0
            for i, (n, k, v, d) in enumerate(plan):
                assert [256, k, v, d] == grid["compact"][i]
                if n < 256:
                    assert i in plans["eligible"]
                    diff += 8 * (30 - d) * ((256 - n) * (16 * (k + v) + 4) - n)
            assert np.all(values("compact", "bytes") - size == diff)
            row.update(
                vector_saving_pct=100 * removed / (8192 * 28),
                passed=gate(np.expm1(delta.mean()), dk.mean(), lost),
            )
        result[name] = row
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))
