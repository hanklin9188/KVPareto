"""Show the actual layer allocations and matched-storage KL comparisons."""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from layer_report import MODELS, ROOT
from layer_solver import OPTIONS
from portable_search import read


def main():
    summary = read(ROOT / "summary.json")
    names = ["Qwen3 0.6B", "Llama 3.2 3B", "Llama 3.2 1B", "SmolLM2 360M"]
    colors = ["#118079", "#c75d25", "#d3e4ef", "#273d66"]
    ink = "#192f4d"
    plt.rcParams.update(
        {
            "svg.hashsalt": "kv-layer",
            "font.size": 10,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
        }
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.7, 1]}
    )
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.19, top=0.69, wspace=0.14)
    fig.text(
        0.03,
        0.89,
        "KVPareto   /   Fixed vs layer-wise KV precision",
        weight="bold",
        size=17,
    )
    fig.text(
        0.03,
        0.80,
        "4,096 tokens   •   batch 4   •   equal KV storage within each model   •   test KL relative to native BF16",
        color="#4c637d",
    )
    for i, ((k, v), color) in enumerate(zip(OPTIONS, colors, strict=True)):
        fig.text(
            0.64 + i * 0.09,
            0.90,
            f"■  K{k}/V{v}",
            color=color,
            weight="bold",
            bbox={
                "facecolor": ink if i == 2 else "white",
                "edgecolor": "none",
                "pad": 2,
            },
        )
    for ax, title in [
        (a, "01   MILP allocation by layer"),
        (b, "02   Mean KL   ·   lower is better"),
    ]:
        ax.set_ylim(-0.55, 3.55)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_title(title, loc="left", pad=12, weight="bold", color=ink)
    a.set_xlim(0, 32)
    a.set_xticks([i + 0.5 for i in range(0, 32, 4)], range(0, 32, 4))
    a.set_yticks([3, 2, 1, 0], names)
    a.set_xlabel("Layer index")
    b.set_yticks([])
    b.set_axisbelow(True)
    b.grid(axis="x", color="#e2eaf1")
    high = 0
    for y, name in zip(range(3, -1, -1), MODELS, strict=True):
        plan = read(ROOT / name / "mix12/allocation.json")
        for i, bits in enumerate(
            zip(plan["key_bits"], plan["value_bits"], strict=True)
        ):
            a.add_patch(
                Rectangle(
                    (i, y - 0.26), 0.92, 0.52, color=colors[OPTIONS.index(bits)], lw=0
                )
            )
        for mode, off, col in [("base", 0.16, "#788da6"), ("mix12", -0.16, "#118079")]:
            z = 1000 * summary[name]["test"][mode]["kl"]
            high = max(high, z)
            b.barh(y + off, z, height=0.25, color=col)
            b.annotate(
                f"{z:.2f}",
                (z, y + off),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
    b.set_xlim(0, high * 1.21)
    b.set_xlabel("KL × 1,000")
    fig.text(0.65, 0.024, "■  Fixed K8/V4", color="#788da6")
    fig.text(0.79, 0.024, "■  Layer-wise MILP", color="#118079")
    path = ROOT.parents[3] / "assets/research/layer.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(x.rstrip() for x in path.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main()
