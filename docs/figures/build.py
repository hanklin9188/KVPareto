"""Rebuild the paper figures from the published run, without CUDA."""

import json
import subprocess
import sys
import tempfile
from html import escape
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pymupdf
import typst

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments/recoverable_kv"
DATA = EXP / "results/full"
OUT = ROOT / "assets/research"
INK = "#10253D"
MUTED = "#445F77"
TEAL = "#007967"
BLUE = "#395BB5"
MINT = "#70F3C2"
PAPER = "#F5F8FC"


def bench(n, mode):
    return json.loads((DATA / f"serving_{n}_4_{mode}.json").read_text())


def value(n, mode, k):
    row = bench(n, mode)
    return row[k] / 2**20 if k == "kv_bytes" else row["median"][k]


class Drawing:
    def __init__(self, name, h, title, bg=PAPER):
        self.path = OUT / (name + ".svg")
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{h}" viewBox="0 0 1200 {h}"><title>{escape(title)}</title>'
        ]
        self.rect(0, 0, 1200, h, bg)

    def rect(self, x, y, w, h, fill, r=0):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'
        )

    def text(self, x, y, s, size, color=INK, weight=400, anchor="start"):
        self.parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(s)}</text>'
        )

    def path_line(self, d, color, width=3):
        self.parts.append(
            f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="none" stroke-linejoin="round"/>'
        )

    def arrow(self, x, y, w):
        self.path_line(f"M{x} {y}h{w}m-9 -8l9 8 -9 8", MUTED)

    def save(self):
        self.path.write_text("\n".join(self.parts + ["</svg>", ""]))


def overview():
    g = Drawing("overview", 318, "Compact vs BF16 CUDA Graph, 16K, batch 4", INK)
    g.text(
        42,
        46,
        "Qwen3-0.6B    /    RTX 4080 SUPER    /    16K context    /    Batch 4    /    Compact vs BF16",
        20,
        MINT,
        700,
    )
    g.text(42, 114, "Recoverable KV Graph", 58, "white", 700)
    g.text(44, 159, "Full-width KV quantization with CUDA Graph replay", 27, "#CAD9EE")
    for i in range(6):
        x = 855 + i * 32
        y = 114 - i * 14
        color = ("#395BB5", "#4975DB", "#7FA2FF", "#1EA897", "#42D4AA", MINT)[i]
        for j in range(4):
            left = x + 32 * j
            g.parts.append(f'<path d="M{left} {y}l28 0 22 28h-28z" fill="{color}"/>')
    g.rect(0, 196, 1200, 122, "#EAF1F9")
    for i, (label, k) in enumerate(
        [
            ("End-to-end throughput", "tps"),
            ("Decode throughput", "decode_tps"),
            ("KV cache footprint", "kv_bytes"),
        ]
    ):
        x = 42 + 397 * i
        a, b = [value(16384, m, k) for m in ("dense", "compact")]
        if i:
            g.rect(x - 28, 219, 2, 76, "#CBD8E7")
        g.text(x, 254, f"{(b / a - 1):+.2%}".replace("-", "−"), 44, TEAL, 700)
        g.text(x, 291, label, 23, INK, 700)
    g.save()


def architecture():
    g = Drawing(
        "architecture", 520, "From validation queries to a fixed streaming cache"
    )
    g.text(34, 46, "01    OFFLINE     /     Choose one format per layer", 25, BLUE, 700)
    for i, (a, b, c) in enumerate(
        [
            ("Calibration", "Validation queries", "50 options × 28 layers"),
            (
                "Score candidates",
                "Metric Head + output error",
                "Bytes + GPU reader time",
            ),
            ("Solve budgets", "MILP selects K bits, V bits,", "rank and recent pages"),
        ]
    ):
        x = 34 + i * 391
        g.rect(x, 69, 348, 123, "#E4EBFE", 13)
        g.text(x + 20, 106, a, 25, INK, 700)
        g.text(x + 20, 141, b, 21)
        g.text(x + 20, 170, c, 21)
        if i < 2:
            g.arrow(x + 353, 131, 32)
    g.path_line("M990 192v63m-8 -9l8 9 8 -9", BLUE)
    g.text(
        34, 245, "02    ONLINE     /     Stream into fixed GPU buffers", 25, TEAL, 700
    )
    g.rect(34, 268, 255, 181, "white", 12)
    g.text(54, 308, "Prefill", 26, INK, 700)
    g.text(54, 343, "Fused packing", 22, MUTED)
    g.rect(54, 362, 212, 2, "#DBE4EF")
    g.text(54, 399, "Decode", 26, INK, 700)
    g.text(54, 430, "Seal on rollover", 22, MUTED)
    g.arrow(295, 358, 32)
    g.rect(336, 268, 440, 181, "#DCF5EC", 12)
    g.text(356, 308, "Paged KV cache", 26, INK, 700)
    for i in range(12):
        color = INK if i == 0 or i >= 8 else TEAL
        g.rect(356 + 34 * i, 334, 28, 54, color, 4)
        if color == TEAL:
            g.rect(356 + 34 * i, 359, 28, 4, "#DCF5EC")
    g.text(356, 426, "BF16", 20, INK, 700)
    g.text(449, 426, "Packed history", 20, TEAL, 700)
    g.text(637, 426, "BF16 tail", 20, INK, 700)
    g.arrow(782, 358, 32)
    g.rect(822, 268, 344, 181, INK, 12)
    g.text(842, 309, "CUDA Graph replay", 25, MINT, 700)
    for i, t in enumerate(
        ["Unpack inside attention", "BF16 Tensor Core MMA", "Merge page outputs"]
    ):
        g.text(842, 348 + 33 * i, t, 21, "white")
    g.text(
        34,
        492,
        "256 tokens per page    /    Example with three extra recent pages    /    Stable slots per request",
        21,
        MUTED,
    )
    g.save()


def chart():
    mpl.rcParams.update(
        {"svg.hashsalt": "recoverable", "font.family": "DejaVu Sans", "text.color": INK}
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.25), facecolor=PAPER)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.75, bottom=0.06, wspace=0.19)
    for j, (ax, key, unit, limit) in enumerate(
        zip(
            axes,
            ["tps", "decode_tps", "kv_bytes"],
            ["End-to-end · tok/s", "Decode · tok/s", "KV cache · MiB"],
            [435, 745, 10000],
            strict=True,
        )
    ):
        ax.set(xlim=(0, limit), ylim=(-0.6, 6.6))
        ax.axis("off")
        ax.set_title(unit, loc="left", fontsize=14, weight="bold", pad=11)
        for n, top in [(8192, 6), (16384, 2)]:
            for i, (mode, color) in enumerate(
                zip(
                    ["dense", "adaptive", "compact"],
                    ["#768BA3", BLUE, TEAL],
                    strict=True,
                )
            ):
                y = top - i
                v = value(n, mode, key)
                ax.barh(y, v, height=0.64, color=color)
                label = f"{v:,.0f}" if j == 2 else f"{v:.2f}"
                ax.text(
                    v + 0.018 * limit,
                    y,
                    label,
                    fontsize=12,
                    va="center",
                    weight="bold" if i == 2 else "normal",
                )
                if j == 0:
                    ax.text(
                        -0.06 * limit,
                        y,
                        ["BF16", "Adaptive", "Compact"][i],
                        ha="right",
                        va="center",
                        fontsize=12,
                    )
    for y, t in [(0.606, "8K"), (0.221, "16K")]:
        fig.text(
            0.012,
            y,
            t,
            weight="bold",
            fontsize=12,
            color=TEAL,
            rotation=90,
            va="center",
        )
    fig.text(
        0.023,
        0.89,
        "Batch 4    /    128 generated tokens per request    /    Median of three warm runs",
        fontsize=14,
        weight="bold",
        color=MUTED,
    )
    path = OUT / "performance.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, EXP / "report_full.py", DATA], check=True)
    overview()
    architecture()
    chart()
    typst.compile(
        str(HERE / "layers.typ"),
        output=str(OUT / "layers.svg"),
        format="svg",
        root=str(ROOT),
    )
    with tempfile.TemporaryDirectory() as tmp:
        for _ in range(2):
            subprocess.run(
                [
                    "pdflatex",
                    "-halt-on-error",
                    "-interaction=batchmode",
                    HERE / "metric.tex",
                ],
                cwd=tmp,
                check=True,
            )
        with pymupdf.open(Path(tmp) / "metric.pdf") as pdf:
            (OUT / "metric.svg").write_text(pdf[0].get_svg_image())


if __name__ == "__main__":
    main()
