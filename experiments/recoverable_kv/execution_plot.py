"""Measured scaling and the tail cost hidden by steady-state throughput."""

import matplotlib.pyplot as plt

from execution_select import ROOT, read


def main():
    report = read(ROOT / "summary.json")
    grid = report["grid"]
    plt.rcParams.update(
        {
            "svg.hashsalt": "kv-execution",
            "font.size": 10,
            "text.color": "#18334b",
            "xtick.color": "#55697e",
            "ytick.color": "#55697e",
        }
    )
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.1, 1, 1.15]}
    )
    fig.subplots_adjust(top=0.68, bottom=0.21, left=0.056, right=0.973, wspace=0.33)
    fig.text(
        0.025,
        0.876,
        "KVPareto   /   Throughput and the wait for token two",
        weight="bold",
        size=18,
    )
    fig.text(
        0.025,
        0.784,
        "Qwen3 0.6B     •     RTX 4080 SUPER     •     8,064 prompt + 128 generated     •     warm CUDA Graph replay",
        color="#516982",
    )
    colors = ["#546e92", "#c45126", "#008275"]
    for ax, title in zip(
        (a, b, c),
        (
            "01   End-to-end tok/s",
            "02   Peak reserved GiB",
            "03   QC31 gap between tokens",
        ),
        strict=True,
    ):
        ax.set_title(title, loc="left", weight="bold", size=11, color="#18334b", pad=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_xlabel("Concurrent requests", labelpad=7)
        ax.set_xticks([4, 8, 12, 16, 20, 24])
        ax.set_xlim(3, 25)
        ax.grid(axis="y", color="#e2eaf0")
    for i, (name, mode) in enumerate(
        zip(("BF16", "QC31", "QC7"), ("dense", "qc", "qc7"), strict=True)
    ):
        fig.text(0.735 + 0.082 * i, 0.88, "●  " + name, color=colors[i], weight="bold")
        rows = [
            grid[k]
            for k in [f"{mode}_{n}_{4 if n <= 8 else 2}" for n in range(4, 25, 4)]
            if k in grid
        ]
        x = [r["b"] for r in rows]
        for ax, key in [(a, "tps"), (b, "reserved_gib")]:
            ax.plot(
                x,
                [r[key] for r in rows],
                color=colors[i],
                marker="o" if i < 2 else "s",
                lw=2 if i < 2 else 0,
                ms=6,
                markeredgecolor="white",
            )
        if mode == "qc":
            for k, color, label in [
                ("gap95", colors[0], "P95"),
                ("gap_max", colors[1], "Maximum"),
            ]:
                c.plot(
                    x,
                    [r[k] for r in rows],
                    color=color,
                    lw=2,
                    marker="o",
                    ms=5,
                    label=label,
                )
    c.set_yscale("log")
    c.set_ylim(4, 9000)
    c.set_yticks([10, 100, 1000], ["10 ms", "100 ms", "1 s"])
    c.minorticks_off()
    c.legend(frameon=False, loc="center right", fontsize=9)
    b.set_ylim(0, 16)
    a.set_ylim(250, 470)
    fig.text(
        0.026,
        0.032,
        "Prefill wave size 4 for batches 4–8 and 2 thereafter. QC7 markers show measured shapes only. QC31 failed the stress KL limit.",
        color="#516982",
        size=9,
    )
    path = ROOT.parents[3] / "assets/research/execution.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(x.rstrip() for x in path.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main()
