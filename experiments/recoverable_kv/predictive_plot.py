"""Render the risk experiment and the matched score ablation from raw measurements."""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from report_head import main as head_report
from report_predictive import evaluate


def main(root, out):
    study = evaluate(root)
    modes = study["modes"]
    ablation = head_report(root)
    mpl.rcParams.update(
        {
            "svg.hashsalt": "kv-risk",
            "font.family": "DejaVu Sans",
            "text.color": "#10253D",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), facecolor="#F5F8FC")
    fig.subplots_adjust(left=0.103, right=0.975, bottom=0.19, top=0.71, wspace=0.58)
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
    ax = axes[2]
    ax.set_title("Metric Head effect on PPL", fontsize=14, weight="bold")
    pg = ablation["pg19"]
    lo, hi = pg["paired_ci95_pct"]
    point = pg["relative_pct"]
    limit = 1.22 * max(abs(lo), abs(hi))
    ax.set(xlim=(-limit, limit), ylim=(-1, 1))
    ax.axis("off")
    ax.axvline(0, ymin=0.22, ymax=0.84, color="#8E9CB2", ls="--")
    ax.plot([lo, hi], [0, 0], lw=3, color="#395BB5")
    ax.scatter([point], [0], s=100, color="#007967", zorder=5)
    ax.text(point, 0.38, f"{point:+.4f}%", fontsize=13, weight="bold", ha="center")
    for x in (lo, hi):
        ax.text(x, -0.38, f"{x:+.4f}%", ha="center", fontsize=11)
    for x, label in zip(
        (0.034, 0.36, 0.696),
        (
            "16 calibration prompts",
            "64 test prompts   /   37 hits each",
            "60 books   /   paired 95% interval",
        ),
        strict=True,
    ):
        fig.text(x, 0.08, label, fontsize=12, color="#445F77")
    fig.savefig(out, metadata={"Date": None})
    plt.close(fig)
    out.write_text("\n".join(s.rstrip() for s in out.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
