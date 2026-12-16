"""Render the native comparison from audited measurements."""

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from portable_search import ROOT, read


def main():
    data = read(ROOT / "summary.json")
    plt.rcParams.update(
        {
            "svg.hashsalt": "kv-portable",
            "font.size": 10,
            "text.color": "#172944",
            "axes.labelcolor": "#516780",
            "xtick.color": "#516780",
            "ytick.color": "#172944",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.65))
    fig.subplots_adjust(left=0.13, right=0.975, bottom=0.21, top=0.70, wspace=0.24)
    fig.text(
        0.022,
        0.89,
        "KVPareto   /   Native CUDA Graph replay",
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.022,
        0.80,
        "RTX 4080 SUPER     •     4 requests × (8,064 prompt + 128 generated)     •     full-width KV pages",
        color="#516780",
    )
    for j, (ax, title, units) in enumerate(
        zip(
            axes,
            ["01   Throughput", "02   Equal storage", "03   Worst test batch"],
            [
                "Output tokens / s   ·   test",
                "Mean KL   ·   validation   (log scale)",
                "Relative PPL change   ·   K8/V4",
            ],
        )
    ):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=9)
        ax.spines[:].set_visible(False)
        ax.set_ylim(-0.55, 2.55)
        ax.set_yticks(
            [2, 1, 0],
            ["Llama 3.2 1B", "SmolLM2 360M", "Qwen3 0.6B"] if j == 0 else [""] * 3,
        )
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="x", color="#e2e8ef")
        ax.set_axisbelow(True)
        ax.set_xlabel(units, labelpad=8)
    teal, blue, orange = "#00796f", "#526d91", "#b14b24"
    a, b, c = axes
    a.set_xlim(0, 640)
    b.set_xscale("log")
    b.set_xlim(0.00085, 0.023)
    b.set_xticks(
        [0.001, 0.002, 0.005, 0.01, 0.02], [".001", ".002", ".005", ".010", ".020"]
    )
    b.minorticks_off()
    c.set_xlim(0, 1.2)
    c.set_xticks([0, 0.25, 0.5, 0.75, 1])
    c.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    for ax, target in [(b, 0.002), (c, 0.5)]:
        ax.axvline(target, color="#9b5070", ls="--", lw=1.4)
    for y, key in zip([2, 1, 0], ["llama", "smol", "qwen"]):
        row = data[key]
        for off, m, color in [(0.17, "dense", blue), (-0.17, "test", teal)]:
            x = row[m]["tps"]
            a.barh(y + off, x, 0.25, color=color)
            a.text(x + 10, y + off, f"{x:.1f}", va="center", size=9, color=color)
        lo, hi = [row["validation"][m]["kl"] for m in ("k8v4", "k4v8")]
        b.plot([lo, hi], [y, y], color="#cbd6e0", lw=3)
        b.scatter([lo, hi], [y, y], c=[teal, orange], s=65, zorder=4)
        b.text(
            (lo * hi) ** 0.5, y + 0.19, f"{hi / lo:.1f}×", ha="center", weight="bold"
        )
        x = row["test"]["worst_pct"]
        color = teal if x <= 0.5 else orange
        c.barh(y, x, 0.31, color=color)
        c.text(
            0.535 if 0.31 < x < 0.5 else x + 0.022,
            y,
            f"{x:.2f}%",
            va="center",
            size=9,
            color=color,
        )
    for x, t, col in [
        (0.66, "■  BF16", blue),
        (0.74, "■  K8/V4", teal),
        (0.82, "■  K4/V8", orange),
        (0.9, "--  Limit", "#9b5070"),
    ]:
        fig.text(x, 0.89, t, color=col, weight="bold")
    path = ROOT.parents[3] / "assets/research/portable.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main()
