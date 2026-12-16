"""Visualize exact search costs separately from unseen-layout prediction."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
d = json.loads((ROOT / "results/adaptive/study.json").read_text())
ink = "#10253D"
teal = "#007967"
blue = "#395BB5"
rust = "#AC422B"
plt.rcParams.update(
    {
        "svg.hashsalt": "adaptive-kv",
        "text.color": ink,
        "ytick.color": ink,
        "xtick.color": ink,
    }
)
fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.5, 5.4), facecolor="#F5F8FC")
fig.subplots_adjust(left=0.064, right=0.98, top=0.72, bottom=0.22, wspace=0.30)
fig.text(
    0.028,
    0.895,
    "Finding one layout and predicting all layouts are different tasks",
    fontsize=20,
    weight="bold",
)
fig.text(
    0.029,
    0.81,
    "Qwen3-0.6B    /    6 layer groups    /    64 combinations    /    GPU Tight included only in the cost search",
    fontsize=13,
)
for ax, title in zip(
    (a, b, c),
    (
        "Variance by interaction order",
        "MILP queries to termination",
        "Unseen layout error  ·  %",
    ),
    strict=True,
):
    ax.set_title(title, loc="left", pad=13, weight="bold", fontsize=13)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE7F1")
mass = np.array(list(d["degree_energy"].values()))
left = np.zeros(4)
for v, col, label in zip(
    [mass[:, 0], mass[:, 1], mass[:, 2:].sum(1)],
    [teal, blue, "#97613B"],
    ["First", "Pair", "Higher"],
    strict=True,
):
    a.barh(np.arange(4), v * 100, height=0.66, left=left, color=col, label=label)
    for i, w in enumerate(v * 100):
        if w > 12:
            a.text(
                left[i] + w / 2,
                i,
                f"{w:.0f}%",
                va="center",
                ha="center",
                color="white",
                weight="bold",
            )
    left += v * 100
a.set_yticks(range(4), ["NLL", "KL", "Risk", "Pass"])
a.set(xlim=(0, 100), xticks=[], ylim=(3.6, -0.6))
a.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.07),
    frameon=False,
    ncol=3,
    handlelength=1,
    columnspacing=1.25,
    fontsize=11,
)
x = [r["kl"] * 1000 for r in d["sweep"]]
y = [r["queries"] for r in d["sweep"]]
b.plot(x, y, "o-", color=blue, lw=2.3)
b.set(xticks=[1, 1.4, 1.8, 2.0, 2.4], ylim=(0, 72), yticks=[0, 20, 40, 65])
b.set_xlabel("KL limit  ×  1,000", labelpad=9, fontsize=12)
b.text(1.12, 63, "No feasible layout", fontsize=11)
b.scatter([2], [3], s=68, color=rust, zorder=4)
b.annotate(
    "QC 31 in 3 queries",
    (2, 3),
    xytext=(1.62, 24),
    color=rust,
    arrowprops={"arrowstyle": "->", "color": rust},
    weight="bold",
)
for key, label, col, style in [
    ("random1", "Linear · random", teal, "--"),
    ("active1", "Linear · active", teal, "-"),
    ("random2", "Pair · random", blue, "--"),
    ("active2", "Pair · active", blue, "-"),
]:
    c.plot(
        d["budgets"],
        np.array(d["prediction"][key]["error"]) * 100,
        ls=style,
        color=col,
        lw=2,
        marker="o" if style == "-" else None,
        ms=4,
        label=label,
    )
c.set(xticks=[8, 16, 24, 32, 40, 48], ylim=(28, 50))
c.legend(frameon=False, loc="upper right", fontsize=10)
c.set_xlabel("Labeled layouts  /  128 splits", labelpad=9, fontsize=12)
path = ROOT.parents[1] / "assets/research/adaptive.svg"
fig.savefig(path, metadata={"Date": None})
path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines()) + "\n")
