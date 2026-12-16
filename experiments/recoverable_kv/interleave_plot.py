"""Draw the actual arrival times of the first request and cohort-level tradeoff."""

import json

import matplotlib.pyplot as plt
import numpy as np

from interleave_report import NAMES, ROOT, summarize


def main():
    r = summarize(ROOT)
    plt.rcParams.update(
        {
            "svg.hashsalt": "kv-wait",
            "font.size": 10,
            "text.color": "#17334f",
            "xtick.color": "#435d74",
            "ytick.color": "#435d74",
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1, 1.12, 1.25]}
    )
    fig.subplots_adjust(left=0.119, right=0.971, top=0.73, bottom=0.22, wspace=0.26)
    a, b, c = axes
    ink = "#17334f"
    fig.text(
        0.029,
        0.892,
        "QC7   /   What does a shorter pause cost?",
        size=18,
        weight="bold",
    )
    fig.text(
        0.03,
        0.807,
        "Qwen3 0.6B     •     RTX 4080 SUPER     •     24 simultaneous requests     •     8,064 input + 128 output tokens",
        color="#49657d",
    )
    palette = [
        "#ab492a",
        "#8399b3",
        "#0a7972",
        "#8399b3",
        "#8399b3",
        "#4c56a7",
        "#8399b3",
    ]
    labels = [
        "Serial",
        "Every 2 waves",
        "Every wave",
        "Single prompt",
        "4,032 tokens",
        "2,016 tokens",
        "1,008 tokens",
    ]
    for ax, title in zip(
        axes,
        [
            "01   Output tokens / s",
            "02   Longest gap (ms)",
            "03   First request over time",
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", pad=13, size=11, color=ink, weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dfe8f0")
    for ax in (a, b):
        ax.set_ylim(-0.6, 6.6)
        ax.axhline(2.5, lw=1, color="#dfe8f0")
    a.set_xlim(0, 555)
    a.set_yticks(range(6, -1, -1), labels)
    b.set_yticks([])
    b.set_xscale("log")
    b.set_xlim(35, 14500)
    b.set_xticks([50, 100, 400, 1000, 4000], ["50", "100", "400", "1k", "4k"])
    b.minorticks_off()
    b.axvline(100, color="#90754d", ls="--", lw=1)
    for i, name in enumerate(NAMES):
        col = palette[i]
        y = 6 - i
        t = r[name]["tps"]
        a.barh(y, t, height=0.5, color=col)
        a.text(t + 10, y, f"{t:.1f}", va="center", size=9, weight="bold")
        gap = r[name]["max_gap"]
        b.plot([35, gap], [y, y], lw=2, color=col)
        b.scatter(gap, y, color=col, s=36, zorder=3)
        b.annotate(
            f"{gap:,.0f}",
            (gap, y),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            size=9,
            weight="bold",
        )
        if i in [0, 2, 5]:
            trials = json.loads((ROOT / f"{name}.json").read_text())[1:]
            run = sorted(trials, key=lambda z: z["seconds"])[1]
            x = np.asarray(run["times_ms"][0]) / 1000
            c.step(
                np.r_[0, x],
                np.arange(129),
                where="post",
                color=col,
                lw=2,
                label=labels[i],
            )
    c.set_ylim(0, 135)
    c.set_xlim(0, 9.2)
    c.set_yticks([0, 32, 64, 96, 128])
    c.legend(loc="upper left", frameon=False, fontsize=8)
    c.set_xlabel("Seconds since admission")
    fig.text(
        0.03,
        0.055,
        "Bars and dots show the median of three timed runs. Dashed line marks 100 ms. Curves show cumulative tokens in the median-throughput run.",
        size=9,
        color="#49657d",
    )
    path = ROOT.parents[3] / "assets/research/interleave.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )


if __name__ == "__main__":
    main()
