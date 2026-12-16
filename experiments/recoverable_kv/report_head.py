"""Matched scoring ablation and layer-blocked checks for incremental predictive information."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from head_ablation import compare
from predictive_plan import FIELDS, costs
from report_predictive import read
from scipy.stats import binomtest, rankdata, spearmanr


def books(d):
    counts = np.array(d["counts"])
    assert len(set(d["hashes"])) == len(counts) == 60
    nll = []
    for name in ("compact", "nohead"):
        r = d["results"][name]
        assert all(
            len(x) == math.ceil(n / 512)
            for x, n in zip(r["nll_512"], counts, strict=True)
        )
        nll.append(np.array(list(map(sum, r["nll_512"]))))
        assert np.isclose(math.exp(nll[-1].sum() / counts.sum()), r["ppl"])
    diff = nll[0] - nll[1]
    rng = np.random.default_rng(20261216)
    ix = rng.integers(len(counts), size=(20000, len(counts)))
    samples = 100 * np.expm1(diff[ix].sum(axis=1) / counts[ix].sum(axis=1))
    # Under pair exchangeability, swapping a book's labels negates its total NLL difference.
    exceed = 0
    for _ in range(100):
        signs = 2 * rng.integers(2, size=(1000, len(diff))) - 1
        exceed += int((abs((signs * diff).sum(axis=1)) >= abs(diff.sum())).sum())
    return {
        "predictions": int(counts.sum()),
        "ppl": {k: r["ppl"] for k, r in d["results"].items()},
        "relative_pct": 100 * math.expm1(diff.sum() / counts.sum()),
        "paired_ci95_pct": np.quantile(samples, [0.025, 0.975]).tolist(),
        "lower": int((diff < 0).sum()),
        "higher": int((diff > 0).sum()),
        "two_sided_p": (exceed + 1) / 100001,
    }


def incremental(rows, validation):
    # Each row is a layer, each column a width. Rank within width, not across bit budgets.
    y = np.mean([d["kl"] for d in validation["contexts"]], axis=0)
    features = []
    for row in rows:
        picks = []
        for kb, vb in validation["widths"]:
            (x,) = [
                t
                for t in row
                if (t["opt"], t["k"], t["v"], t["delay"]) == (7, kb, vb, 0)
            ]
            picks.append([x[k] for k in ("projected", "predictive", "metric")])
        features.append(picks)
    features = np.asarray(features)
    # Residualize both sides against the same controls. Keep the three widths together.
    z = rankdata(np.concatenate([features, y[:, :, None]], axis=2), axis=0) - 14.5

    def residual(col):
        out = []
        for w in range(3):
            x = z[:, w, :2]
            a = z[:, w, col]
            out.append(a - x @ np.linalg.lstsq(x, a, rcond=None)[0])
        return np.stack(out, axis=1)

    head, target = residual(2), residual(3)
    norm = np.linalg.norm(head) * np.linalg.norm(target)
    rho = (head * target).sum() / norm
    rng = np.random.default_rng(21)
    orders = np.argsort(rng.random((20000, len(y))), axis=1)
    null = (head[orders] * target).sum(axis=(1, 2)) / norm
    # No test-layer target or feature enters the training rank transform.
    predictions = [np.zeros_like(y) for _ in range(2)]
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        for w in range(3):
            x = features[train, w]
            design = rankdata(x, axis=0) - 14
            test = features[i, w]
            point = (x < test).sum(0) + 0.5 * (x == test).sum(0) - 13.5
            for output, n in zip(predictions, (2, 3), strict=True):
                beta = np.linalg.lstsq(
                    design[:, :n], rankdata(y[train, w]) - 14, rcond=None
                )[0]
                output[i, w] = point[:n] @ beta
    corrs = [
        [float(spearmanr(p[:, w], y[:, w]).statistic) for w in range(3)]
        for p in predictions
    ]
    return {
        "partial_rank_correlation": float(rho),
        "exploratory_layer_permutation_p": float(
            (1 + (abs(null) >= abs(rho)).sum()) / 20001
        ),
        "loo_without_metric": corrs[0],
        "loo_with_metric": corrs[1],
    }


def questions(a, b):
    assert len(a) == len(b) == 96
    assert len({x["index"] for x in a}) == len(a)
    wins = losses = 0
    for x, y in zip(a, b, strict=True):
        assert x["index"] in range(104, 200)
        assert all(x[k] == y[k] for k in ("hash", "gold", "index"))
        for d in (x, y):
            assert d["hit"] == (d["gold"] == d["answer"])
        wins += int(x["hit"] and not y["hit"])
        losses += int(y["hit"] and not x["hit"])
    return {
        "n": len(a),
        "compact": sum(x["hit"] for x in a),
        "nohead": sum(x["hit"] for x in b),
        "gained": wins,
        "lost": losses,
        "mcnemar_exact_p": binomtest(wins, wins + losses).pvalue
        if wins + losses
        else 1.0,
    }


def main(root):
    pair = compare(root)
    for key in ("compact", "risk_matched"):
        assert (
            pair[key]["changed_layers"]
            == read(root, "head_pairs")[key]["changed_layers"]
        )
    for name, obj in (("compact", "max"), ("nohead", "projected")):
        assert all(
            read(root, name + "/allocation")[k] == pair["compact"][obj][k]
            for k in FIELDS
        )
    return {
        "changed_layers": {name: x["changed_layers"] for name, x in pair.items()},
        "pg19": books(read(root, "head_pg")),
        "paragraph": questions(read(root, "head_compact"), read(root, "head_nohead")),
        "incremental": incremental(costs(root), read(root, "interventions")),
    }


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2, allow_nan=False))
