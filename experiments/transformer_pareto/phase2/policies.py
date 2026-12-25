"""Length-aware choice over measured, quality-screened GPU policies."""

from itertools import combinations
from statistics import median

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from search.choose import solve

LENGTHS = (32, 128, 256, 512, 1024)


def families(scores):
    def pick(kind, n):
        order = sorted(range(28), key=lambda i: scores[i][kind])
        return [kind if i in order[:n] else "bf16" for i in range(28)]

    return [
        {
            "qc7": {"kv": True},
            "kv192": {"kv": True, "layout": [192, 8, 8, 0]},
            "kv224": {"kv": True, "layout": [224, 8, 4, 0]},
        },
        {"head8": {"head": 8}},
        {"ai": {"attn": "int8"}, "af": {"attn": "fp8"}, "asplit": {"attn": "fp8-int8"}},
        {
            "mi": {"mlp": "int8"},
            "mf": {"mlp": "fp8"},
            "split": {"mlp": "fp8-int8"},
            "dual": {"mlp": "bf16-int8"},
            "safe7": {"mlp": pick("fp8-int8", 7)},
            "safe14": {"mlp": pick("fp8-int8", 14)},
            "safei": {"mlp": pick("int8", 7)},
            "first7": {"mlp": ["fp8-int8"] * 7 + ["bf16"] * 21},
        },
    ]


FIXED = [
    "bf16",
    "qc7",
    "qc7__head8",
    "kv192__head8",
    "kv224__head8__ai__mi",
    "qc7__head8__ai__mi",
    "qc7__mi",
    "ai__mi",
    "af__mf",
    "qc7__af__mf",
    "qc7__split",
    "qc7__dual",
    "qc7__head8__asplit__split",
    "qc7__head8__split",
    "qc7__head8__dual",
    "qc7__head8__mi",
    "qc7__head8__safe7",
    "qc7__head8__first7",
    "qc7__head8__safe14",
    "kv192__head8__safei",
]


def key(n):
    return () if n == "bf16" else tuple(n.split("__"))


def fit(runs):
    # An offline cohort emits its first tokens during prefill. Measure the
    # marginal decode time AFTER the last first token, including API overhead.
    pairs = []
    for r in runs:
        p = max(t[0] for t in r["times"])
        assert all(len(t) == 128 for t in r["times"])
        d = (r["seconds"] - p) / 127
        assert d > 0
        pairs.append([p, d])
    return pairs


def forecast(pairs, n, upper=False):
    samples = [p + (n - 1) * d for p, d in pairs]
    return max(samples) if upper else median(samples)


def crossing(a, b):
    # First integer horizon at which the second median-coefficient line wins.
    pa, da = np.median(a, axis=0)
    pb, db = np.median(b, axis=0)
    if db >= da:
        return None
    return max(1, int(np.ceil((pb - pa) / (da - db))) + 1)


def portfolio(curves, k=2, upper=True, allowed=None):
    """Minimize worst relative regret over a finite set of requested horizons."""
    names = sorted(curves)
    costs = np.array([[forecast(curves[x], l, upper) for x in names] for l in LENGTHS])
    # Exact worst-case regret on the rectangular product of observed
    # timing intervals. The selected candidate cannot be its own adversary.
    low = (
        np.array(
            [
                [min(p + (l - 1) * d for p, d in curves[x]) for x in names]
                for l in LENGTHS
            ]
        )
        if upper
        else costs
    )
    regret = np.zeros_like(costs)
    for j in range(len(names)):
        if len(names) > 1:
            regret[:, j] = np.maximum(
                0, costs[:, j] / np.delete(low, j, axis=1).min(axis=1) - 1
            )
    if allowed is not None:
        for i, l in enumerate(LENGTHS):
            for j, name in enumerate(names):
                if not allowed[name][str(l)]:
                    regret[i, j] = np.inf
    n = len(names)
    # A threshold is feasible iff <=k chosen policies cover all horizons.
    for threshold in np.unique(regret[np.isfinite(regret)]):
        cover = (regret <= threshold).astype(float)
        sol = milp(
            np.ones(n),
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=[
                LinearConstraint(cover, 1, np.inf),
                LinearConstraint(np.ones(n), 0, k),
            ],
        )
        if sol.status == 2:
            continue
        if not sol.success:
            raise RuntimeError(sol.message)
        selected = np.flatnonzero(sol.x > 0.5)
        route = {
            str(l): names[min(selected, key=lambda j: (regret[i, j], costs[i, j]))]
            for i, l in enumerate(LENGTHS)
        }
        return {"route": route, "bound": float(threshold)}
    raise ValueError("No feasible policy")


def select(rows):
    curves = {n: r["curve"] for n, r in rows.items() if r["guard"]}
    if not curves:
        raise ValueError("No feasible policy including BF16")
    short = min(curves, key=lambda n: forecast(curves[n], 32))
    fast = min(curves, key=lambda n: median(t[1] for t in curves[n]))
    pairs = {}
    for a, b in combinations(sorted(curves), 2):
        if median(t[1] for t in curves[a]) < median(t[1] for t in curves[b]):
            a, b = b, a
        c = crossing(curves[a], curves[b])
        if c is not None:
            # Earliest horizon after which b dominates for every pair of trial lines
            # in the observed range through the end of our 1024-token domain.
            last = max(
                (
                    l
                    for l in range(1, max(LENGTHS) + 1)
                    if forecast(curves[b], l, True)
                    > min(p + (l - 1) * d for p, d in curves[a])
                ),
                default=0,
            )
            pairs[a + " vs " + b] = {
                "median": c,
                "stable": last + 1 if last < max(LENGTHS) else None,
            }
    return {
        "prefix": portfolio(
            curves,
            2,
            allowed={
                n: rows[n].get("allowed", dict.fromkeys(map(str, LENGTHS), True))
                for n in curves
            },
        ),
        "one": portfolio(curves, 1),
        "two": portfolio(curves, 2),
        "nominal": portfolio(curves, 2, False),
        "short": short,
        "decode": fast,
        "crossings": pairs,
    }


def summarize(d, BUDGET=16000, TTFT=10000):
    r = {
        "peak_mib": d["peak_mib"],
        "seconds": median(x["seconds"] for x in d["runs"]),
        "tps": median(len(x["times"]) * 128 / x["seconds"] for x in d["runs"]),
        "ttft_ms": median(max(t[0] for t in x["times"]) * 1000 for x in d["runs"]),
    }
    for k in ("robust_kl", "robust_pct", "lost"):
        r[k] = max(q[k] for q in d["quality"])
    r["pass"] = solve({"x": r}, BUDGET, TTFT) is not None
    r["guard"] = r["pass"] and r["robust_kl"] <= 0.0018 and r["robust_pct"] <= 0.45
    # Closing the prefix set protects earlier generated tokens, even if
    # their errors would be diluted by later, easier continuations.
    prefixes = d["quality"][-1].get("prefixes", {})
    r["allowed"] = {}
    r["prefix_pass"] = {}
    for l in LENGTHS:
        relevant = [v for h, v in prefixes.items() if int(h) <= l]
        r["allowed"][str(l)] = r["guard"] and all(
            v["robust_kl"] <= 0.0018 and v["robust_pct"] <= 0.45 for v in relevant
        )
        r["prefix_pass"][str(l)] = r["pass"] and all(
            v["robust_kl"] <= 0.002 and v["robust_pct"] <= 0.5 for v in relevant
        )
    return r
