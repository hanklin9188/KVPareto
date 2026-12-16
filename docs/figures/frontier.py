"""Render the measured feasibility map and matched native comparison."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pymupdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "experiments/recoverable_kv/results/qc"
OUT = ROOT / "assets/research"
INK = "#10253D"
PAPER = "#F5F8FC"


def read(name):
    return json.loads((DATA / (name + ".json")).read_text())


def search(summary):
    d = read("decision")
    good = set(map(int, d["stable"]))
    cuts = summary["cuts"]
    assert len(good) == 35 and len(cuts) == 9 and d["robust"] == "31"
    assert [13, 8] in cuts and 9 in good
    cells = []
    for i in range(64):
        assert (i in good) == all(i & mask != val for mask, val in cuts)
        x, y = 31 + 28 * (i % 8), 190 - 23 * (i // 8)
        fill, text = ("ice", "sea") if i in good else ("rose", "rust")
        border = "draw=rust,line width=1.3pt" if i & 13 == 8 else "draw=none"
        if i in (31, 9):
            fill, text = "sea", "white"
        cells.append(
            rf"\path[fill={fill},{border},rounded corners=2pt] ({x - 12},{y - 9}) rectangle ({x + 12},{y + 9});"
        )
        cells.append(rf"\node[text={text},font=\bfseries] at ({x},{y}) {{{i:02d}}};")
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        (p / "cells.tex").write_text("\n".join(cells))
        for _ in range(2):
            subprocess.run(
                [
                    "pdflatex",
                    "-halt-on-error",
                    "-interaction=nonstopmode",
                    HERE / "search.tex",
                ],
                cwd=p,
                check=True,
            )
        with pymupdf.open(p / "search.pdf") as pdf:
            assert len(pdf) == 1
            svg = pdf[0].get_svg_image(matrix=pymupdf.Matrix(2, 2))
        (OUT / "search.svg").write_text(svg)


def frontier(summary):
    plt.rcParams.update(
        {
            "svg.hashsalt": "rk-frontier",
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(12, 4.9),
        facecolor=PAPER,
        gridspec_kw={"width_ratios": [1, 1.25]},
    )
    fig.subplots_adjust(left=0.135, right=0.91, bottom=0.19, top=0.72, wspace=0.32)
    fig.text(
        0.036,
        0.89,
        "What does faster decoding cost in quality?",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.036,
        0.805,
        "8K context    /    Batch 4    /    Native CUDA Graph    /    KL measured against BF16",
        fontsize=12,
    )
    for ax, title in [
        (a, "End-to-end throughput  ·  tok/s"),
        (b, "Cumulative mean KL  ·  log scale"),
    ]:
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=11)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE7F1")
    a.set(xlim=(0, 480), ylim=(-0.5, 3.5), xticks=[0, 100, 200, 300, 400])
    a.set_yticks([3, 2, 1, 0], ["BF16", "Compact", "QC 31", "GPU Tight"])
    b.set_yscale("log")
    b.set(xlim=(0, 130), ylim=(0.0004, 0.15), xticks=[8, 32, 64, 96, 128])
    b.set_yticks([0.001, 0.01, 0.1], ["0.001", "0.01", "0.1"])
    b.minorticks_off()
    b.set_xlabel("Prediction position", fontsize=11, color=INK, labelpad=9)
    b.axhline(0.002, color="#56687C", ls="--", lw=1.5)
    b.text(4, 0.00265, "Target  0.002", fontsize=10, color="#46576B")
    for y, (name, col, mark) in enumerate(
        [
            ("gpu_tight", "#B24C32", "^"),
            ("qc", "#395BB5", "s"),
            ("compact", "#007967", "o"),
            ("dense", "#768BA3", None),
        ]
    ):
        stats = summary["native"][name]
        t = stats["tps"]
        a.barh(y, t, height=0.48, color=col)
        a.text(t + 8, y, f"{t:.1f}", fontsize=12, weight="bold", va="center")
        a.scatter(
            stats["replicates"], [y + 0.33] * len(stats["replicates"]), color=col, s=21
        )
        data = np.asarray(read("native_8192_" + name)["token_kl"])
        assert data.shape == (4, 128) and np.isclose(data.mean(), stats["kl"])
        if name == "dense":  # KL to itself is zero, outside a log scale.
            assert stats["kl"] == 0
            continue
        x = np.arange(8, 129, 8)
        v = data.mean(0).cumsum()[x - 1] / x
        b.plot(x, v, color=col, marker=mark, ms=5, lw=2)
        b.annotate(
            f"{v[-1]:.5f}",
            (128, v[-1]),
            xytext=(8, [0, 6, -8][y]),
            textcoords="offset points",
            va="center",
            color=col,
            weight="bold",
            fontsize=10,
        )
    path = OUT / "frontier.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    summary = read("summary")
    frontier(summary)
    search(summary)
