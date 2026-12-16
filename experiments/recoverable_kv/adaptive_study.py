"""Separate exact optimum discovery from prediction on unseen configurations."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from adaptive_search import language_bounds, search
from qc_solve import COUNT, LIMITS, K, decide, design

BUDGETS = (8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48)
SEEDS = 128


def features(order):
    z = 2 * ((np.arange(COUNT)[:, None] >> np.arange(K)) & 1) - 1
    return np.stack(
        [
            z[:, cols].prod(axis=1)
            for k in range(order + 1)
            for cols in combinations(range(K), k)
        ],
        axis=1,
    ).astype(float)


def predict(x, y, ids):
    a = x[ids]
    prior = np.eye(a.shape[1])
    prior[0, 0] = 0
    cov = np.linalg.inv(a.T @ a + prior)
    score = x @ cov @ a.T @ y[ids]
    var = ((x @ cov) * x).sum(axis=1)
    return score, var


def replay(y, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.arange(1, COUNT))
    test = perm[:16]
    pool = perm[16:]
    results = {}
    for degree in (1, 2):
        x = features(degree)
        for active in (False, True):
            ids = [0, *pool[:7]]
            records = []
            for budget in BUDGETS:
                assert len(ids) == budget and not set(test).intersection(ids)
                score, var = predict(x, y, ids)
                diff = np.where(score[test] >= 0, 1, -1) - y[test]
                assert np.count_nonzero(diff) == (diff == 2).sum() + (diff == -2).sum()
                records.append([int((diff == 2).sum()), int((diff == -2).sum())])
                if budget == BUDGETS[-1]:
                    break
                left = pool[~np.isin(pool, ids)]
                if active:
                    priority = np.abs(score[left]) / np.sqrt(1 + var[left])
                    left = left[np.argsort(priority, kind="stable")]
                ids.extend(left[:4])
            results[("active" if active else "random") + str(degree)] = records
    return results


def prompt_study(cal, decision):
    # Exhaust all subsets of each axis separately, holding the other axis fixed.
    table = design()
    names = list(table)
    cost = np.array([table[k]["us"] for k in names])
    stable = np.array([k in decision["stable"] for k in names])

    def record(ok):
        choices = np.argmin(np.where(ok, cost, np.inf), axis=1)
        assert ok.any(axis=1).all()
        return {
            "subsets": len(ok),
            "winner_hits": int((choices == names.index(decision["robust"])).sum()),
            "false_accepts": float((ok & ~stable).sum(axis=1).mean()),
            "false_rejects": float((~ok & stable).sum(axis=1).mean()),
        }

    gold = np.array([decision["worst"][k] for k in names])
    result = {}
    for field, rows in (
        ("wiki", cal["wiki"]),
        ("retrieval", [r for r in cal["retrieval"] if r["answers"]["0"] == r["gold"]]),
    ):
        series = []
        for size in range(1, len(rows) + 1):
            idx = np.array(list(combinations(range(len(rows)), size)))
            if field == "retrieval":
                lost = np.array(
                    [[r["answers"][k] != r["gold"] for k in names] for r in rows]
                )
                ok = (lost[idx].mean(1) <= LIMITS[2]) & (gold[:, :2] <= LIMITS[:2]).all(
                    axis=1
                )
            else:

                def passed(sub, windows=rows):
                    def avg(k, metric):
                        return np.mean([windows[i]["scores"][k][metric] for i in sub])

                    base = min(avg("bf16", "nll"), avg("0", "nll"))
                    return np.array(
                        [
                            avg(k, "nll") - base <= LIMITS[0]
                            and avg(k, "kl") <= LIMITS[1]
                            for k in names
                        ]
                    )

                ok = []
                for subset in idx:
                    checks = [passed(subset)]
                    if size > 1:
                        checks.extend(passed(np.delete(subset, j)) for j in range(size))
                    ok.append(np.all(checks, axis=0))
                ok = np.array(ok) & (gold[:, 2] <= LIMITS[2])
            series.append(record(ok))
        result[field] = series
    return result


def monotone_certificate(y):
    """A matching lower bound and a matching-size repair prove the exact distance."""
    failed = np.flatnonzero(y < 0)
    passed = np.flatnonzero(y > 0)
    graph = (failed[:, None] & passed[None, :]) == failed[:, None]
    match = maximum_bipartite_matching(csr_matrix(graph), perm_type="column")
    # From unmatched failures follow alternating paths. Complement on the left
    # plus reachable passes on the right gives a minimum vertex cover.
    left = match == -1
    while True:
        right = graph[left].any(axis=0)
        new = left | np.isin(match, np.flatnonzero(right))
        if np.array_equal(new, left):
            break
        left = new
    # Downward closure of uncovered passes leaves every uncovered label intact.
    keep = passed[~right]
    ids = np.arange(len(y))[:, None]
    repaired = ((ids & keep) == ids).any(axis=1)
    edits = np.flatnonzero(repaired != (y > 0))
    pairs = [[int(failed[i]), int(passed[j])] for i, j in enumerate(match) if j >= 0]
    assert len(edits) == len(pairs)
    return {"pairs": pairs, "edits": edits.tolist()}


def spectrum(values):
    # On the complete, balanced cube the signed product basis is orthogonal.
    basis = features(K)
    coeff = basis.T @ values / COUNT
    np.testing.assert_allclose(basis @ coeff, values, atol=1e-12)
    orders = np.array([i.bit_count() for i in range(COUNT)])
    # features() groups columns by degree, not binary mask.
    orders.sort()
    mass = np.stack([(coeff[orders == j] ** 2).sum(axis=0) for j in range(1, K + 1)])
    return (mass / mass.sum(axis=0)).T.tolist()


def study(cal):
    d = decide(cal)
    table = design()
    winner, trace = search(table, lambda k: d["worst"][k])
    assert winner == d["robust"]
    y = np.array([1 if str(i) in d["stable"] else -1 for i in range(COUNT)])
    edges = [
        (i, i | 1 << j) for i in range(COUNT) for j in range(K) if not i & (1 << j)
    ]
    flips = [[i, j] for i, j in edges if y[i] < y[j]]
    all_runs = [replay(y, s) for s in range(SEEDS)]
    summary = {}
    for key in all_runs[0]:
        raw = np.array([run[key] for run in all_runs])
        err = raw.sum(-1) / 16
        summary[key] = {
            "error": err.mean(0).tolist(),
            "false_accepts": raw[:, :, 0].mean(0).tolist(),
            "false_rejects": raw[:, :, 1].mean(0).tolist(),
        }
    sweep = []
    for kl in range(10, 25, 2):
        limits = LIMITS.copy()
        limits[1] = kl / 10000
        pick, queries = search(table, lambda k: d["worst"][k], limits=limits)
        sweep.append({"kl": float(limits[1]), "winner": pick, "queries": len(queries)})
    return {
        "monotone": monotone_certificate(y),
        "degree_energy": dict(
            zip(
                ("nll", "kl", "risk", "pass"),
                spectrum(
                    np.column_stack(
                        (np.array([d["worst"][str(i)] for i in range(COUNT)]), y)
                    )
                ),
                strict=True,
            )
        ),
        "sweep": sweep,
        "winner": winner,
        "trace": trace,
        "recoveries": flips,
        "edges": len(edges),
        "degradations": sum(int(y[i] > y[j]) for i, j in edges),
        "budgets": BUDGETS,
        "seeds": SEEDS,
        "prediction": summary,
        "samples": prompt_study(cal, d),
    }


def audit(live, cal):
    d = decide(cal)
    assert live["winner"] == d["robust"]
    for kind, field in (("wiki", "scores"), ("retrieval", "answers")):
        for row, ref in zip(live[kind], cal[kind], strict=True):
            assert row["hash"] == ref["hash"]
            if kind == "retrieval":
                assert row["gold"] == ref["gold"] and row["index"] == ref["index"]
                assert all(ref[field][k] == v for k, v in row[field].items())
            else:
                for k, v in row[field].items():
                    for metric in ("kl", "nll"):
                        np.testing.assert_allclose(
                            ref[field][k][metric], v[metric], atol=1e-6
                        )

    def measure(k):
        bounds = language_bounds(live["wiki"], k)
        if np.any(bounds > LIMITS[:2]):
            return bounds
        anchors = [r for r in live["retrieval"] if r["answers"]["0"] == r["gold"]]
        return [
            *bounds,
            sum(r["answers"][k] != r["gold"] for r in anchors) / len(anchors),
        ]

    winner, trace = search(design(), measure)
    assert winner == live["winner"] and trace == live["trace"]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    cal = json.loads((root / "qc/cal.json").read_text())
    out = root / "adaptive"
    out.mkdir(exist_ok=True)
    data = study(cal)
    if (out / "adaptive.json").exists():
        audit(json.loads((out / "adaptive.json").read_text()), cal)
    (out / "study.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
