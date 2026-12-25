"""One binary per measured end-to-end policy, no additive quality assumption."""

import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def stats(d, baseline):
    ref = baseline["hits"]
    if len(ref) != len(d["hits"]) or not any(ref):
        raise ValueError("Need matched probes and at least one BF16 hit")
    lost = sum(a and not b for a, b in zip(ref, d["hits"], strict=True)) / sum(ref)
    w = np.array(d["windows"])
    base = np.array(baseline["windows"])
    delta = w[:, 0] - base[:, 0]

    def worst(x):
        return (
            float(max(x.mean(), (x.sum() - x.min()) / (len(x) - 1)))
            if len(x) > 1
            else float(x[0])
        )

    return {
        "delta_pct": 100 * (d["ppl"] / baseline["ppl"] - 1),
        "robust_pct": 100 * math.expm1(worst(delta)),
        "robust_kl": worst(w[:, 1]),
        "lost": lost,
    }


def solve(records, budget, ttft):
    keys = list(records)
    rows = list(records.values())
    limits = [budget, ttft, 0.5, 0.002, 0.05]
    matrix = np.array(
        [
            [r[k] for r in rows]
            for k in ["peak_mib", "ttft_ms", "robust_pct", "robust_kl", "lost"]
        ]
    )
    feasible = np.all(matrix <= np.array(limits)[:, None], axis=0)
    if not feasible.any():
        return None
    throughput = np.array([r["tps"] for r in rows])
    result = milp(
        -throughput,
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=[
            LinearConstraint(np.ones(len(rows)), 1, 1),
            LinearConstraint(matrix * 10000, -np.inf, np.array(limits) * 10000),
        ],
    )
    if not result.success:
        raise RuntimeError(result.message)
    i = result.x.argmax()
    assert feasible[i] and np.isclose(throughput[i], throughput[feasible].max())
    return keys[i]
