"""Audit cached interventions against native replays without loading model weights."""

import sys
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import spearmanr

from layer_report import MODELS
from layer_solver import OPTIONS
from output_select import accept, catalogue, choose
from portable_search import quality, read, save

ROOT = Path(__file__).parent / "results/output"


def crossfit(x, n):
    # Compare response surfaces on exactly the same ordered exchange pairs.
    start = 2 + 3 * n
    actual = x[:, start:]
    singles = x[:, 2:start].reshape(len(x), n, 3)
    predicted = np.stack(
        [
            singles[:, i, 1] + singles[:, j, 2] - x[:, 1]
            for i in range(n)
            for j in range(n)
            if i != j
        ],
        axis=1,
    )
    folds = []
    for a, b in [(slice(0, 4), slice(4, 8)), (slice(4, 8), slice(0, 4))]:
        reference = actual[b].mean(0)
        record = {}
        for method, matrix in [("joint", actual), ("additive", predicted)]:
            estimate = matrix[a].mean(0)
            record[method] = {
                "spearman": float(spearmanr(estimate, reference).statistic),
                "heldout_ratio": float(reference[estimate.argmin()] / x[b, 1].mean()),
            }
        folds.append(record)
    return folds


def audit(folder, n):
    x = np.array(read(folder / "losses.json"))
    assert np.all(x[:, 0] == 0) and np.all(x[:, 1] > 0)
    index = choose(x, n)
    rows = catalogue(n)
    locked = read(folder / "locked.json")
    assert index == locked["index"] and locked["choice"] == accept(locked["validation"])
    test = read(folder / "test.json")
    for key, i in [("fixed", 1), ("swap", index)]:
        plan = read(folder / key / "allocation.json")
        assert plan["plan"] == [7] * n and plan["delay_pages"] == [0] * n
        pairs = list(zip(plan["key_bits"], plan["value_bits"], strict=True))
        assert pairs == [OPTIONS[j] for j in rows[i]] and sum(map(sum, pairs)) == 12 * n
        for split, scores in [("validation", locked["validation"]), ("test", test)]:
            row = scores[key]
            assert len(row["seconds"]) == 4 and row["tps"] == 512 / median(
                row["seconds"][1:]
            )
            assert all(
                v == row[k] for k, v in quality(folder / split, key, 2, 4096).items()
            )
    # Relative to fixed, each entry below changes just one layer.
    singles = x[:, 2 : 2 + 3 * n].reshape(8, n, 3)
    mean = singles.mean(axis=0)
    layer_effects = [
        {
            "layer": i,
            **{
                tag: {
                    "delta_kl": float(mean[i, j] - x[:, 1].mean()),
                    "wins": int((singles[:, i, j] < x[:, 1]).sum()),
                }
                for j, tag in enumerate(("k4v8", "k4v4", "k8v8"))
            },
        }
        for i in range(n)
    ]
    report = {
        "layer_effects": layer_effects,
        "cases": len(rows),
        "changes": {str(i): OPTIONS[v] for i, v in enumerate(rows[index]) if v},
        "choice": locked["choice"],
        "probe_delta": 100 * (x[:, index].mean() / x[:, 1].mean() - 1),
        "crossfit": crossfit(x, n),
    }
    for split, scores in [("validation", locked["validation"]), ("test", test)]:
        report[split] = {
            k: 100 * (scores["swap"][k] / scores["fixed"][k] - 1)
            for k in ["tps", "kl", "ppl", "stress_kl"]
        }
    return report


def confirmation(root):
    folder = root / "confirmation"
    scores = {}
    hashes = {b["hash"] for b in read(root / "large/test.json")["fixed"]["batches"]}
    for key in ("dense", "fixed", "swap"):
        row = read(folder / f"{key}.json")
        assert row["tps"] == 512 / median(row["seconds"][1:])
        assert all(row[k] == v for k, v in quality(folder, key, 4, 4096).items())
        assert not hashes.intersection(b["hash"] for b in row["batches"])
        scores[key] = row
    return {
        k: 100 * (scores["swap"][k] / scores["fixed"][k] - 1)
        for k in ["tps", "ppl", "kl", "stress_kl"]
    }


def main(root):
    out = {k: audit(root / k, n) for k, (n, _, _) in MODELS.items()}
    if (root / "confirmation").exists():
        print("confirmation", confirmation(root))
    save(root / "summary.json", out)
    for k, r in out.items():
        print(k, r["choice"], r["test"])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
