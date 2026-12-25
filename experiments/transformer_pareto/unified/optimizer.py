"""Multiple-choice MILP with signed pair coefficients and measured no-good cuts."""

from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

FIELDS = ("seconds", "peak_mib", "ttft_ms", "robust_pct", "robust_kl", "lost")


def design(blocks):
    keys = [k for block in blocks for k in block]
    group = [i for i, b in enumerate(blocks) for _ in b]
    pairs = [
        (i, j) for i, j in combinations(range(len(keys)), 2) if group[i] != group[j]
    ]
    return keys, group, pairs


def encode(names, keys, pairs):
    x = np.array([int(k in names) for k in keys])
    return np.r_[x, [x[i] * x[j] for i, j in pairs]].astype(float)


def model(blocks, measured, gram):
    keys, _, pairs = design(blocks)

    def vector(names):
        return np.array([measured[names][k] for k in FIELDS])

    base = vector(())
    coef = np.zeros((len(keys) + len(pairs), len(base)))
    for i, k in enumerate(keys):
        coef[i] = vector((k,)) - base
    if gram is None:
        return base, coef
    for n, (i, j) in enumerate(pairs, len(keys)):
        coef[n, 4] = 2 * gram[i, j]
    # Fit only the unexplained pair residuals, preserving all measured singletons.
    observed = [k for k in measured if len(k) > 1]
    if observed:
        x = np.stack([encode(k, keys, pairs) for k in observed])
        err = np.stack([vector(k) - base for k in observed]) - x @ coef
        z = x[:, len(keys) :]
        coef[len(keys) :] += z.T @ np.linalg.solve(z @ z.T + 0.2 * np.eye(len(z)), err)
    return base, coef


def propose(blocks, measured, gram, budget, ttft, *, excluded=()):
    keys, group, pairs = design(blocks)
    n = len(keys)
    base, c = model(blocks, measured, gram)
    rows = []
    limits = []

    def add(terms, rhs):
        rows.append(terms)
        limits.append(rhs)

    for g in set(group):
        add({i: 1 for i in range(n) if group[i] == g}, 1)
    for k, (i, j) in enumerate(pairs, n):
        add({k: 1, i: -1}, 0)
        add({k: 1, j: -1}, 0)
        add({i: 1, j: 1, k: -1}, 1)
    for names in (*measured, *excluded):
        add(
            {i: 1 if key in names else -1 for i, key in enumerate(keys)}, len(names) - 1
        )
    for i, limit in enumerate([budget, ttft, 0.5, 0.002, 0.05], 1):
        factor = 1e5 if i == 4 else 1.0
        add(dict(enumerate(c[:, i] * factor)), (limit - base[i]) * factor)
    m = csr_matrix([[row.get(j, 0) for j in range(len(c))] for row in rows])
    sol = milp(
        c[:, 0] * 1000,
        bounds=Bounds(0, 1),
        integrality=np.r_[np.ones(n), np.zeros(len(pairs))],
        constraints=LinearConstraint(m, -np.inf, limits),
    )
    if sol.status == 2:
        return None
    if not sol.success:
        raise RuntimeError(sol.message)
    choice = tuple(k for k, v in zip(keys, sol.x[:n], strict=True) if v > 0.5)
    assert choice not in measured
    return choice


def evaluate(blocks, measured, gram, names):
    keys, _, pairs = design(blocks)
    base, c = model(blocks, measured, gram)
    return dict(
        zip(FIELDS, (base + encode(names, keys, pairs) @ c).tolist(), strict=True)
    )
