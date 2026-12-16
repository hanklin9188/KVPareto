"""Recompute the predictive study and verify the constraints against the exported plans."""

import json
import sys
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import binomtest, spearmanr

from predictive_plan import BASE, FIELDS, costs, metrics

MODES = ("dense", "compact", "predictive", "guarded")


def correlation(rows, validation):
    observed = np.mean([d["kl"] for d in validation["contexts"]], axis=0)
    scores = {k: [] for k in ("projected", "predictive")}
    for row in rows:
        picks = []
        for kb, vb in validation["widths"]:
            (opt,) = [
                x
                for x in row
                if (x["opt"], x["k"], x["v"], x["delay"]) == (7, kb, vb, 0)
            ]
            picks.append(opt)
        for k, values in scores.items():
            values.append([x[k] for x in picks])
    assert observed.shape == (28, 3) and len(validation["contexts"]) == 8
    result = {}
    for name, items in scores.items():
        x = np.asarray(items)
        result[name] = [
            float(spearmanr(x[:, j], observed[:, j]).statistic) for j in range(3)
        ]
        result[name].append(float(spearmanr(x.flatten(), observed.flatten()).statistic))
    return result


def paired(reference, actual, *, include_drifts=False):
    assert len(reference) == len(actual) == 64
    assert [x["index"] for x in reference] == list(range(40, 104))
    shifts = []
    losses = gains = 0
    for a, b in zip(reference, actual, strict=True):
        assert (a["hash"], a["gold"], a["index"]) == (b["hash"], b["gold"], b["index"])
        assert b["hit"] == (b["answer"] == b["gold"])
        i = int(str(a["gold"])[0])
        r = max((j for j in range(10) if j != i), key=lambda j: a["digits"][j])
        margin = a["digits"][i] - a["digits"][r]
        delta = b["digits"][i] - b["digits"][r] - margin
        shifts.append(abs(delta) / max(1.0, abs(margin)))
        gains += int(b["hit"] and not a["hit"])
        losses += int(a["hit"] and not b["hit"])
    return {
        **({"drifts": shifts} if include_drifts else {}),
        "correct": sum(x["hit"] for x in actual),
        "gains": gains,
        "losses": losses,
        "margin_drift": float(np.mean(shifts)),
        "paired_p": binomtest(gains, gains + losses).pvalue if gains + losses else 1.0,
    }


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def evaluate(root):
    rows = costs(root)
    cal = read(root, "sensitivities")
    intervention = read(root, "interventions")
    ref = read(root, "retrieval_dense")
    assert [x["index"] for x in cal["retrieval"]] == list(range(24, 40))
    assert len(cal["wiki"]) == 8
    assert not {x["hash"] for x in cal["retrieval"]} & {x["hash"] for x in ref}
    assert not {x["hash"] for x in cal["wiki"]} & {
        x["hash"] for x in intervention["contexts"]
    }
    result = {"spearman": correlation(rows, intervention), "modes": {}}
    for mode in MODES:
        old = mode in ("dense", "compact")
        profile = read(root, "serving_8192_4_" + mode)
        native = read(root, "native_8192_" + mode)
        assert native["hash"] == read(root, "native_8192_dense")["hash"]
        assert (
            profile["batch"] == 4
            and profile["length"] == 8192
            and len(profile["samples"]) == 4
        )
        for key, v in profile["median"].items():
            assert np.isclose(v, median(s[key] for s in profile["samples"][1:]))
        byte_count = profile["kv_bytes"] + profile["reader_workspace_bytes"]
        if mode != "dense":
            plan = read(BASE if old else root, mode)
            spec = read(root, mode + "/allocation")
            assert all(spec[f] == plan[f] for f in FIELDS)
            estimates = metrics(rows, plan)
            assert estimates["bytes"] >= byte_count
            for k, v in estimates.items():
                if not old:
                    assert np.isclose(plan[k], v, rtol=1e-7, atol=1e-12)
            # Compact is a frozen reference. A local timing table changes its
            # cost estimates, while the saved ratios describe the original GPU run.
            compare_saved = not old or not (root / "candidates.json").exists()
            for k, label in (("bytes", "capacity"), ("us", "reader")):
                if not compare_saved:
                    continue
                ratio = estimates[k] / sum(row[0][k] for row in rows)
                assert ratio <= plan[label + "_limit"] + 1e-8 and np.isclose(
                    ratio, plan[label + "_ratio"]
                )
            if mode == "guarded":
                assert estimates["risk"] <= plan["epsilon"] + 1e-7
        else:
            estimates = {
                "bytes": byte_count,
                "us": sum(row[0]["us"] for row in rows),
                "predictive": 0.0,
                "risk": 0.0,
            }
        new = read(root, "retrieval_" + mode)
        passage = read(BASE if old else root, ("long_" if old else "passage_") + mode)[
            "passage_retrieval_en"
        ]
        original = read(BASE, "long_dense")["passage_retrieval_en"]
        assert [x["hash"] for x in passage] == [x["hash"] for x in original]
        assert not {x["index"] for x in passage} & {
            x["index"] for x in cal["retrieval"] + new
        }
        ppl = {}
        for name, d in read(BASE if old else root, "ppl_" + mode).items():
            base = read(BASE, "ppl_dense")[name]
            assert d["hashes"] == base["hashes"] and d["counts"] == base["counts"]
            assert np.isclose(np.exp(sum(d["nll"]) / sum(d["counts"])), d["ppl"])
            ppl[name] = d["ppl"]
        result["modes"][mode] = dict(
            estimates=estimates,
            **paired(ref, new),
            passage=100 * sum(x["score"] for x in passage) / len(passage),
            ppl=ppl,
            native_kl=native["kl"],
            timing=profile["median"],
        )
    result["guard_vs_predictive"] = paired(
        read(root, "retrieval_predictive"), read(root, "retrieval_guarded")
    )
    # Both differences use the same dense reference and competitor per question.
    drifts = [
        np.array(
            paired(ref, read(root, "retrieval_" + m), include_drifts=True)["drifts"]
        )
        for m in ("predictive", "guarded")
    ]
    diff = drifts[1] - drifts[0]
    rng = np.random.default_rng(20261216)
    samples = diff[rng.integers(64, size=(20000, 64))].mean(axis=1)
    result["guard_minus_predictive_drift"] = {
        "mean": float(diff.mean()),
        "paired_ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])), indent=2, allow_nan=False))
