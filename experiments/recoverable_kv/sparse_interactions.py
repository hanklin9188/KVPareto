"""Sparse Walsh regression with 128 paired splits. Never certify from predictions."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from adaptive_study import SEEDS, features
from qc_solve import COUNT, LIMITS, K, design

ROOT = Path(__file__).parent / "results"
TERMS = [s for degree in range(K + 1) for s in combinations(range(K), degree)]
X = features(K)
ORDER = np.array([len(s) for s in TERMS])
BUDGETS = (8, 16, 24, 32, 40, 48)


def fit(ids, values, degree=K, sparse=True):
    """Fit one response. The intercept is always present and unpenalized."""
    a = X[ids]
    y = values[ids]

    def regress(cols):
        b = a[:, cols]
        gram = b.T @ b + np.diag([0] + [1] * (len(cols) - 1))
        return np.linalg.solve(gram, b.T @ y)

    if not sparse:
        cols = np.flatnonzero(ORDER <= degree).tolist()
        return cols, regress(cols)
    cols = [0]
    for _ in range(min(12, len(ids) // 3)):
        residual = y - a[:, cols] @ regress(cols)
        gain = np.abs(a.T @ residual) / np.sqrt(np.maximum(1, ORDER))
        gain[ORDER > degree] = 0
        gain[cols] = 0
        if gain.max() < 1e-10:
            break
        cols.append(int(gain.argmax()))
    return cols, regress(cols)


def infer(ids, values, degree, sparse):
    predictions = []
    terms = []
    for y in values.T:
        cols, w = fit(ids, y, degree, sparse)
        predictions.append(X[:, cols] @ w)
        terms.append(
            [
                {"groups": list(TERMS[i]), "weight": float(v)}
                for i, v in zip(cols, w, strict=True)
            ]
        )
    return np.stack(predictions, axis=1), terms


def study():
    decision = json.loads((ROOT / "qc/decision.json").read_text())
    values = np.array([decision["worst"][str(i)] for i in range(COUNT)]) / LIMITS
    valid = (values <= 1).all(axis=1)
    assert set(map(str, np.flatnonzero(valid))) == set(decision["stable"])
    costs = design()
    times = np.array([costs[str(i)]["us"] for i in range(COUNT)])
    out = {}
    for name, degree, sparse in [
        ("linear", 1, False),
        ("pair", 2, False),
        ("sparse_pair", 2, True),
        ("sparse_all", 6, True),
    ]:
        rows = []
        for budget in BUDGETS:
            stats = []
            for seed in range(SEEDS):
                perm = np.random.default_rng(seed).permutation(np.arange(1, COUNT))
                test = perm[:16]
                ids = np.r_[0, perm[16 : 16 + budget - 1]]
                pred, terms = infer(ids, values, degree, sparse)
                guess = (pred[test] <= 1).all(axis=1)
                truth = valid[test]
                # Rank for measurement only. Check the proposed winner against the hidden labels.
                proposed = test[guess]
                wrong = bool(
                    len(proposed) and not valid[proposed[times[proposed].argmin()]]
                )
                stats.append(
                    [
                        np.mean(guess != truth),
                        np.sum(guess & ~truth),
                        np.sum(~guess & truth),
                        wrong,
                        len(proposed) > 0,
                        sum(len(t["groups"]) >= 3 for group in terms for t in group),
                    ]
                )
            stats = np.array(stats)
            rows.append(
                {
                    "budget": budget,
                    "error": stats[:, 0].mean(),
                    "false_accepts_per_split": stats[:, 1].mean(),
                    "false_rejects_per_split": stats[:, 2].mean(),
                    "invalid_first": int(stats[:, 3].sum()),
                    "proposals": int(stats[:, 4].sum()),
                    "high_order_terms": stats[:, 5].mean(),
                }
            )
        out[name] = rows
    pred, terms = infer(np.arange(COUNT), values, K, True)
    return {
        "splits": SEEDS,
        "curves": out,
        "full_fit": dict(zip(("nll", "kl", "risk"), terms, strict=True)),
        "full_fit_mistakes": np.flatnonzero((pred <= 1).all(axis=1) != valid).tolist(),
    }


if __name__ == "__main__":
    target = ROOT / "loop"
    target.mkdir(exist_ok=True)
    (target / "sparse.json").write_text(
        json.dumps(study(), indent=2, allow_nan=False) + "\n"
    )
