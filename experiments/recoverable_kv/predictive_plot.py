"""Render the risk experiment from raw measurements."""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from report_predictive import evaluate


def main(root, out):
    study = evaluate(root)
    modes = study["modes"]

    mpl.rcParams.update(
        {
            "svg.hashsalt": "kv-risk",
            "font.family": "DejaVu Sans",
            "text.color": "#10253D",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), facecolor="#F5F8FC")
    fig.subplots_adjust(left=0.15, right=0.975, bottom=0.19, top=0.71, wspace=0.58)
    fig.text(
        0.025,
        0.88,
        "Retrieval risk    /    Calibration vs held-out behavior",
        fontsize=18,
        weight="bold",
    )
    for k, (ax, label) in enumerate(
        zip(axes[:2], ["Predicted risk", "Observed margin drift"], strict=True)
    ):
        ax.set(xlim=(0, 0.069), ylim=(-0.5, 2.5))
        ax.set_title(label, loc="left", weight="bold", fontsize=14)
        ax.axis("off")
        for i, (mode, c) in enumerate(
            zip(
                ("compact", "predictive", "guarded"),
                ("#758CA3", "#395BB5", "#007967"),
                strict=True,
            )
        ):
            row = modes[mode]
            v = row["margin_drift"] if k else row["estimates"]["risk"]
            ax.barh(2 - i, v, color=c, height=0.48)
            ax.text(-0.002, 2 - i, mode.title(), ha="right", va="center", fontsize=11)
            ax.text(
                v + 0.001, 2 - i, f"{v:.4f}", va="center", fontsize=11, weight="bold"
            )
    for x, label in zip(
        (0.06, 0.54),
        (
            "16 calibration prompts",
            "64 test prompts   /   37 hits each",
        ),
        strict=True,
    ):
        fig.text(x, 0.08, label, fontsize=12, color="#445F77")
    fig.savefig(out, metadata={"Date": None})
    plt.close(fig)
    out.write_text("\n".join(s.rstrip() for s in out.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
