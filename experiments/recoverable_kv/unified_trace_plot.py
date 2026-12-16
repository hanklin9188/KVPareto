"""Render the two largest QC7 kernel costs and the fixed-slot replay curve."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parent
    tile, split = json.loads(
        (root / "results/unified_execution/nsight.json").read_text()
    )
    colors = ["#007568", "#3061b3"]
    ink = "#102944"
    plt.rcParams.update(
        {
            "svg.hashsalt": "qc7-nsight",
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
    fig.subplots_adjust(left=0.15, right=0.96, bottom=0.23, top=0.70, wspace=0.40)
    fig.text(0.04, 0.88, "QC7   /   Where GPU time goes", size=19, weight="bold")
    fig.text(
        0.04,
        0.79,
        "Nsight Systems    ·    RTX 4080 SUPER    ·    24 requests    ·    8,064 input + 128 output tokens each",
        size=11,
    )
    for j, row in enumerate((tile, split)):
        costs = [
            next(k["ms"] for k in row["kernels"] if k["name"] == n and k["phase"] == p)
            for n, p in [
                ("_mma_base", "graph"),
                ("flash_fwd_kernel", "prefill"),
                ("_seal", "pack"),
            ]
        ]
        for i, t in enumerate(costs):
            y = 2 - i + 0.17 - j * 0.34
            pct = t / row["kernel_ms"] * 100
            a.barh(y, pct, 0.28, color=colors[j])
            a.text(pct + 0.7, y, f"{pct:.2f}%", va="center", fontsize=9)
        y = [v["mean_ms"] for v in row["mma_by_active_slots"].values()]
        b.plot(
            range(1, 25),
            y,
            color=colors[j],
            label=["4,032 × 14", "2,016 × 28"][j],
            lw=2.8 if j == 0 else 1.6,
            ls="-" if j == 0 else "--",
        )
    a.set(
        yticks=[2, 1, 0],
        yticklabels=[
            "Decode _mma_base",
            "Prefill FlashAttention",
            "Prefill KV packing",
        ],
        xlim=(0, 50),
        xlabel="Share of summed kernel time (%)",
    )
    b.set(
        xlim=(1, 24),
        ylim=(0, 20),
        xticks=[1, 4, 8, 12, 16, 20, 24],
        xlabel="Active requests in a 24-slot graph",
        ylabel="_mma_base per replay (ms)",
    )
    b.grid(axis="y", alpha=0.22)
    b.legend(loc="lower right", frameon=False)
    fig.text(
        0.04,
        0.04,
        "One warmed trace per schedule. The two curves nearly coincide. Each replay includes 25 calls to _mma_base.",
        size=10,
    )
    path = root.parents[1] / "assets/research/nsight.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )


if __name__ == "__main__":
    main()
