"""Regenerate the joint study figure from audited results."""

import matplotlib.pyplot as plt
import numpy as np

from loop_report import ROOT, read

INK = "#10253D"
TEAL = "#007967"
BLUE = "#395BB5"
RUST = "#B04E34"
GRAY = "#6683A9"


def plot():
    data = read(ROOT / "summary.json")
    curves = read(ROOT / "sparse.json")["curves"]
    plt.rcParams.update(
        {
            "svg.hashsalt": "kvpareto-loop",
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 5.55), facecolor="#F5F8FC")
    fig.subplots_adjust(left=0.055, right=0.98, top=0.73, bottom=0.235, wspace=0.30)
    fig.text(
        0.032,
        0.89,
        "Can a calibrated KV layout survive a change of workload?",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.032,
        0.807,
        "Left and center    /    Qwen3-0.6B at 8K                 Right    /    2K reconstructed history, all layers quantized",
        fontsize=13,
    )
    for ax, title in zip(
        (a, b, c),
        ("Unseen layout error  ·  %", "Native KL  ×  1,000", "Mean test KL  ×  1,000"),
        strict=True,
    ):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE7F1")
        ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=13)
    for k, col, label in [
        ("pair", GRAY, "Pair"),
        ("sparse_all", BLUE, "Sparse 1–6"),
        ("linear", TEAL, "Linear"),
    ]:
        points = curves[k]
        a.plot(
            [x["budget"] for x in points],
            [100 * x["error"] for x in points],
            color=col,
            lw=2.5,
            marker="o",
            label=label,
        )
    a.set(xticks=[8, 16, 24, 32, 40, 48], ylim=(18, 49))
    a.set_xlabel("Measured layouts", labelpad=9, fontsize=12)
    a.legend(frameon=False, fontsize=10)
    keys = [
        "0",
        data["native"]["selection"]["primary"],
        *data["native"]["selection"]["reserve"],
    ]
    for key, col in zip(dict.fromkeys(keys), [TEAL, BLUE, RUST]):
        vals = [
            r["kl"] * 1000
            for split in ("validation", "test", "confirm")
            if key in data["native"][split]
            for r in read(ROOT / split / f"run_{key}.json")["blocks"]
        ]
        b.scatter(
            np.arange(len(vals)),
            vals,
            s=50,
            color=col,
            label="Compact" if key == "0" else f"QC {key}",
        )
    b.set_xticks(range(6), ["V1", "V2", "T1", "T2", "C1", "C2"])
    b.set(xlim=(-0.45, 5.45), ylim=(0, max(2.5, b.get_ylim()[1])))
    b.axvline(1.5, color="#CFDCEB")
    b.axvline(3.5, color="#CFDCEB")
    b.axhline(2, color=RUST, ls="--")
    for j, (key, label, col) in enumerate(
        [
            ("all_8", "K8/V8", GRAY),
            ("all_8_4", "K8/V4", TEAL),
            ("all_4_4", "K4/V4", RUST),
        ]
    ):
        v = [r[key]["kl"] * 1000 for r in data["models"].values()]
        c.bar(np.arange(3) + (j - 1) * 0.25, v, 0.23, color=col, label=label)
    c.set_xticks(range(3), ["Qwen3", "Llama 3.2", "SmolLM2"])
    c.axhline(2, color=RUST, ls="--")
    for ax in (b, c):
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            frameon=False,
            ncol=3,
            columnspacing=0.9,
            handlelength=1,
            fontsize=11,
        )
    path = ROOT.parents[3] / "assets/research/loop.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    plot()
