"""Regenerate the active-request figure from published event and Nsight data."""

import json

import matplotlib.pyplot as plt

from active_report import ROOT


def draw():
    summary = json.loads((ROOT / "summary.json").read_text())
    profile = json.loads((ROOT / "attention.json").read_text())
    ms = summary["one_ms"]
    colors = ["#526981", "#007868", "#cd6526", "#3358b0"]
    modes = ["fixed", "exit", "compact", "active"]
    labels = ["B24", "B24 + early exit", "Buckets", "Buckets + early exit"]
    ink = "#102944"
    plt.rcParams.update(
        {
            "svg.hashsalt": "qc7-active",
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    f, (a, b) = plt.subplots(1, 2, figsize=(12, 5.8))
    f.subplots_adjust(left=0.075, right=0.96, bottom=0.26, top=0.71, wspace=0.27)
    f.text(
        0.045,
        0.89,
        "QC7   /   GPU cost as requests enter and leave",
        size=19,
        weight="bold",
    )
    f.text(
        0.045,
        0.805,
        "RTX 4080 SUPER    ·    Qwen3-0.6B    ·    8,064 input tokens    ·    128 output tokens    ·    24 slots",
        size=11,
    )
    xs = [1, 4, 8, 16, 24]
    for i, m in enumerate(modes):
        if i < 2:
            a.axhline(ms[m + "_24"], color=colors[i], ls="--", lw=1.8)
        else:
            a.plot(xs, [ms[f"{m}_{x}"] for x in xs], color=colors[i], marker="o", lw=2)
        v = profile["tile_" + m]["mean_ms_by_active"]
        b.plot(
            range(1, 25),
            [v[str(j)] for j in range(1, 25)],
            label=labels[i],
            color=colors[i],
            lw=2.1,
            ls="--" if i < 2 else "-",
            marker="." if i >= 2 else None,
        )
    for axis, title, xlabel, ylabel in [
        (
            a,
            "A    One live request",
            "Captured graph capacity",
            "Full graph replay (ms)",
        ),
        (
            b,
            "B    4,032 tokens × 14 layers",
            "Active requests",
            "25 × _mma_base per replay (ms)",
        ),
    ]:
        axis.set_title(title, loc="left", weight="bold", color=ink, pad=12)
        axis.set(xlabel=xlabel, ylabel=ylabel, xticks=xs, ylim=(0, 20))
        axis.grid(axis="y", alpha=0.18)
        axis.set_axisbelow(True)
    f.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.076), frameon=False)
    f.text(
        0.048,
        0.04,
        "A   CUDA events. B24 dashed lines are fixed references.      B   Nsight Systems. Averages over 219 replays per method.",
        size=10,
    )
    path = ROOT.parents[3] / "assets/research/active.svg"
    f.savefig(path, metadata={"Date": None})
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )


if __name__ == "__main__":
    draw()
