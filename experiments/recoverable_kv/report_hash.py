"""Audit raw hash aggregation records and generate the comparison table and plot."""

import json
import math
import sys
from pathlib import Path
from statistics import mean

from hash_plan import plans


def report(root):
    def load(name):
        return json.loads((root / (name + ".json")).read_text())

    windows = load("windows")
    probes = load("retrieval")
    grid = load("grid")
    saved = load("plans")
    assert len(grid) == 28 and all(len(row) == 30 for row in grid)
    assert len(windows) == len({x["hash"] for x in windows}) == 8
    assert len(probes) == len({x["hash"] for x in probes}) > 0
    assert load("meta")["predictions_per_block"] == 128
    for name, p in plans(grid).items():
        assert all(p[f] == saved[name][f] for f in ("groups", "k", "v"))
        assert p["capacity_ratio"] <= p["capacity_limit"] + 1e-8
        assert p["vector_ratio"] <= p["vector_limit"] + 1e-8
    names = windows[0]["modes"].keys()
    assert all(x["answers"].keys() == names for x in probes)
    assert all(x["modes"].keys() == names for x in windows)
    out = {}
    for name in names:
        rows = [x["modes"][name] for x in windows]
        assert all(
            len(x["per_layer"]) == 28
            and math.isclose(mean(x["per_layer"]), x["relative"])
            for x in rows
        )
        size = mean(x["bytes"] for x in rows) / 2**20
        if name in saved:
            assert math.isclose(size, 896 * saved[name]["capacity_ratio"])
        if "-" in name:
            n = int(name.split("-")[1])
            assert size == 28 * (512 * 4096 + 30 * 8 * n * 513) / 2**20
        out[name] = {
            "MiB": size,
            "compression": 896 / size,
            "error": mean(x["relative"] for x in rows),
            "KL": mean(x["kl"] for x in rows),
            "PPL": math.exp(mean(math.log(x["ppl"]) for x in rows)),
            "hits": sum(x["answers"][name] == x["gold"] for x in probes),
            "layers": [mean(x["per_layer"][i] for x in rows) for i in range(28)],
        }
    assert out["dense"]["MiB"] == 896 and out["dense"]["KL"] == 0
    print(
        f"| Mode | KV MiB | Ratio | Relative error | KL | PPL | Hits / {len(probes)} |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name in sorted(out, key=lambda n: (n != "dense", n)):
        x = out[name]
        print(
            f"| {name} | {x['MiB']:.2f} | {x['compression']:.2f}× | {x['error']:.2%} | {x['KL']:.5f} | {x['PPL']:.3f} | {x['hits']} |"
        )
    return out


def plot(out, path):
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "svg.hashsalt": "hash-kv",
            "font.size": 10,
            "text.color": "#10253d",
            "axes.labelcolor": "#10253d",
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.1]}
    )
    fig.subplots_adjust(left=0.075, right=0.975, top=0.76, bottom=0.2, wspace=0.28)
    fig.text(0.055, 0.89, "What survives KV aggregation?", weight="bold", size=20)
    fig.text(
        0.055,
        0.815,
        "Qwen3-0.6B    /    WikiText-2    /    8 × 128 predictions    /    Lower is better",
        size=11,
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="y", color="#dbe4ee")
        ax.set_axisbelow(True)
    colors = [
        "#9aaab9",
        "#8095bb",
        "#d09c47",
        "#2858b0",
        "#a56493",
        "#657e42",
        "#00816c",
    ]
    for method, color in zip(
        ["random", "simhash", "pca", "kmeans", "query_hash", "query_cluster", "guided"],
        colors,
        strict=True,
    ):
        x = [224, 192, 128, 64, 32]
        left.plot(
            range(5),
            [out[f"{method}-{i}"]["KL"] for i in x],
            "o-",
            label=method.replace("_", " "),
            color=color,
            lw=2,
            ms=4,
        )
    left.set_xticks(range(5), x)
    left.set_xlabel("Representatives per 256-token page", labelpad=10)
    left.set_ylabel("Output KL (log scale)")
    left.set_yscale("log")
    left.legend(frameon=False, ncol=2, fontsize=8, loc="lower right")
    for name, c, dx, dy in [
        ("compact", "#778ca3", 6, -10),
        ("quant_only", "#2858b0", -65, 8),
        ("joint", "#00816c", 8, 4),
        ("tight", "#00816c", 8, 1),
        ("guided-128", "#a56493", 8, -3),
        ("gated", "#d09c47", -38, 10),
    ]:
        x = out[name]
        right.scatter(x["MiB"], x["KL"], s=70, color=c)
        right.annotate(
            name.replace("_", " "),
            (x["MiB"], x["KL"]),
            xytext=(dx, dy),
            textcoords="offset points",
            weight="bold",
            color=c,
        )
    right.set(
        xlim=(220, 950),
        ylim=(0.00035, 0.65),
        yscale="log",
        ylabel="Output KL (log scale)",
    )
    right.set_xlabel("Stored KV payload at 8K (MiB)", labelpad=10)
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(l.rstrip() for l in path.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    result = report(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        plot(result, Path(sys.argv[2]))
