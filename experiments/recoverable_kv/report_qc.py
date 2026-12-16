"""Verify the selection, independent audit, and native performance comparison."""

import json
import math
import sys
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import beta

from qc_solve import COUNT, FULL, LIMITS, decide, design, metrics, vector


def upper(losses, eligible):
    if not 0 <= losses <= eligible:
        raise ValueError("Invalid counts")
    if eligible == losses:
        return 1.0
    return float(beta.ppf(0.95, losses + 1, eligible - losses))


def audit(cal, test, d):
    assert [x["index"] for x in test["retrieval"]] == [
        *range(40, 104),
        *range(136, 200),
    ]
    assert len(test["wiki"]) == 12
    for field in ("wiki", "retrieval"):
        records = cal[field] + test[field]
        assert len({x["hash"] for x in records}) == len(records)
    names = {"0", "tight", d["robust"], d["winner"], d["additive"]}
    for split, expected in [(cal, set(design())), (test, names)]:
        for row in split["wiki"]:
            assert row["scores"].keys() == expected | {"bf16"}
        for row in split["retrieval"]:
            assert row["answers"].keys() == expected
    m = metrics(test)
    index = np.random.default_rng(103).integers(0, 12, (20000, 12))

    def values(name, key):
        return np.array([x["scores"][name][key] for x in test["wiki"]])

    for name, r in m.items():
        r["upper95"] = upper(r["losses"], r["eligible"])
        r["risk_certified"] = bool(r["upper95"] <= LIMITS[2])
        r["empirical_pass"] = bool(np.all(vector(r) <= LIMITS))
        r["ppl_change_pct"] = 100 * math.expm1(r["delta_nll"])
        b = values(name, "nll")[index].mean(1)
        ref = np.minimum(
            values("0", "nll")[index].mean(1), values("bf16", "nll")[index].mean(1)
        )
        r["ppl_change_pct_ci95"] = np.quantile(
            100 * np.expm1(b - ref), [0.025, 0.975]
        ).tolist()
        r["kl_ci95"] = np.quantile(
            values(name, "kl")[index].mean(1), [0.025, 0.975]
        ).tolist()
    return m


def exposure(native, holdout, key):
    # Exploratory two-layout policy, routing independent whole batches.
    c, q = native["compact"], native["qc"]
    base = min(c["ppl"], native["dense"]["ppl"])
    a, b = holdout["0"], holdout[key]
    constraints = [
        ("risk", 0.0, b["upper95"], 0.05),
        ("nll", a["delta_nll"], b["delta_nll"], math.log1p(0.005)),
        ("kl", a["kl"], b["kl"], 0.002),
        (
            "native_nll",
            math.log(c["ppl"] / base),
            math.log(q["ppl"] / base),
            math.log1p(0.005),
        ),
        ("native_kl", c["kl"], q["kl"], 0.002),
    ]
    if max(c["MiB"], q["MiB"]) > 3584 * 0.6 or any(
        x > limit for _, x, y, limit in constraints
    ):
        return None
    caps = {
        label: min(1.0, (limit - x) / (y - x)) if y > x else 1.0
        for label, x, y, limit in constraints
    }
    rho = min(caps.values()) if q["tps"] > c["tps"] else 0.0
    return {
        "caps": caps,
        "share": rho,
        "ideal_tps": 1 / ((1 - rho) / c["tps"] + rho / q["tps"]),
    }


def report(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    cal = read("cal")
    d = read("decision")
    assert d == decide(cal)
    holdout = audit(cal, read("test"), d)
    native = {}
    table = design()
    for mode, key in [
        ("dense", None),
        ("compact", "0"),
        ("gpu_tight", "tight"),
        ("qc_add", d["additive"]),
        ("qc", d["robust"]),
    ]:
        q = read("native_8192_" + mode)
        assert q["hash"] == read("native_8192_dense")["hash"] and q["mode"] == mode
        assert math.isclose(q["kl"], np.mean(q["token_kl"]), abs_tol=1.0e-8)
        runs = []
        for folder in [""] if mode in ("dense", "qc_add") else ["", "r2/", "r3/"]:
            profile = read(folder + "serving_8192_4_" + mode)
            assert (
                profile["mode"],
                profile["length"],
                profile["batch"],
                len(profile["samples"]),
            ) == (mode, 8192, 4, 4)
            assert profile["capture_s"] > 0
            assert profile["kv_bytes"] == (table[key]["bytes"] if key else FULL)
            for sample in profile["samples"]:
                assert math.isclose(sample["total_s"] * sample["tps"], 512)
                assert math.isclose(sample["tpot_ms"] * sample["decode_tps"], 4000)
            for k, v in profile["median"].items():
                assert math.isclose(v, median(s[k] for s in profile["samples"][1:]))
            runs.append(profile["median"])
        stats = {k: median(s[k] for s in runs) for k in runs[0]}
        native[mode] = {
            "MiB": profile["kv_bytes"] / 2**20,
            "ppl": q["ppl"],
            "kl": q["kl"],
            "top1": q["agreement"],
            "replicates": [r["tps"] for r in runs],
            **stats,
        }
    x = native["qc"]
    x["ppl_change_pct"] = 100 * (
        x["ppl"] / min(native["dense"]["ppl"], native["compact"]["ppl"]) - 1
    )
    x["language_pass"] = bool(x["ppl_change_pct"] <= 0.5 and x["kl"] <= LIMITS[1])
    selected = holdout[d["robust"]]
    gate = bool(
        selected["empirical_pass"]
        and selected["risk_certified"]
        and x["language_pass"]
        and x["MiB"] <= 0.6 * 3584
    )
    from qc_solve import minimum_cover

    bad = [np.any(d["worst"][str(i)] > LIMITS) for i in range(COUNT)]
    cuts = minimum_cover(bad, d["robust_faces"])
    return {
        "holdout": holdout,
        "native": native,
        "qc_change_pct": {
            base: {
                k: 100 * (x[k] / native[base][k] - 1)
                for k in ("tps", "decode_tps", "MiB", "p95_ms", "ppl")
            }
            for base in ("dense", "compact")
        },
        "release_gate": gate,
        "cuts": cuts,
        "routing_model": exposure(native, holdout, d["robust"]),
    }


def plot(root, result, path):
    import matplotlib.pyplot as plt

    plt.rcParams["svg.hashsalt"] = "qc-kv"

    from qc_solve import approximation

    choice = json.loads((root / "decision.json").read_text())
    data = choice["calibration"]
    exact = np.stack([vector(data[str(i)]) for i in range(COUNT)])
    approx = approximation(exact, 1)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    fig.subplots_adjust(left=0.083, bottom=0.19, right=0.97, top=0.75, wspace=0.35)
    fig.text(
        0.045,
        0.89,
        "Can quality constraints survive compression?",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.045,
        0.81,
        "Qwen3-0.6B    /    RTX 4080 SUPER    /    8K × batch 4    /    128 output tokens",
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3e9f2")
    left.set_xlabel("Additive KL estimate × 1,000")
    left.set_ylabel("Measured calibration KL × 1,000")
    left.plot([0.8, 2.4], [0.8, 2.4], color="#9eadbf", lw=1)
    left.axhline(2, ls="--", color="#b25743")
    left.axvline(2, ls="--", color="#b25743")
    for label, ids, c in [
        ("Feasible", choice["feasible"], "#007867"),
        (
            "Rejected",
            [str(i) for i in range(COUNT) if str(i) not in choice["feasible"]],
            "#b25743",
        ),
    ]:
        ix = [int(i) for i in ids]
        left.scatter(
            1000 * approx[ix, 1], 1000 * exact[ix, 1], c=c, label=label, s=27, alpha=0.8
        )
    left.legend(frameon=False, loc="upper left", fontsize=9)
    for tag, shift in [("robust", (16, -23)), ("additive", (-50, 9))]:
        i = int(choice[tag])
        left.annotate(
            str(i),
            (1000 * approx[i, 1], 1000 * exact[i, 1]),
            xytext=shift,
            textcoords="offset points",
            weight="bold",
            arrowprops={"arrowstyle": "-"},
        )
    right.set_yticks(
        [3, 2, 1, 0], ["BF16", "Compact", "QC " + choice["robust"], "GPU Tight"]
    )
    right.set_xlim(0, 460)
    right.set_xlabel("End-to-end throughput  /  tok/s")
    for y, mode, c in [
        (3, "dense", "#768BA3"),
        (2, "compact", "#007967"),
        (1, "qc", "#395BB5"),
        (0, "gpu_tight", "#b25743"),
    ]:
        v = result["native"][mode]
        right.barh(y, v["tps"], 0.42, color=c)
        right.scatter(v["replicates"], [y + 0.33] * len(v["replicates"]), color=c, s=18)
        right.text(v["tps"] + 9, y, f"{v['tps']:.1f}", va="center", weight="bold")
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(x.rstrip() for x in path.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    summary = report(directory)
    if len(sys.argv) > 2:
        plot(directory, summary, Path(sys.argv[2]))
    print(json.dumps(summary, indent=2, allow_nan=False))
