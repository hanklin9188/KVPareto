"""Rebuild the paper figures from the published run, without CUDA."""

import json
import subprocess
import sys
from html import escape
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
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
    data = json.loads((EXP / "results/qc/summary.json").read_text())
    compact, qc = (data["native"][k] for k in ("compact", "qc"))
    g = Drawing("overview", 337, "KVPareto / QC 31 vs Compact", INK)
    g.text(
        40,
        45,
        "Qwen3-0.6B    /    RTX 4080 SUPER    /    8K context    /    Batch 4",
        21,
        MINT,
        700,
    )
    g.text(39, 111, "KVPareto", 57, "white", 700)
    g.text(
        42,
        157,
        "Quality-constrained GPU-aware MILP for KV cache layouts",
        26,
        "#CAD9EE",
    )
    for i in range(64):
        ok = all(i & m != v for m, v in data["cuts"])
        color = MINT if i == 31 else ("#39A99B" if ok else "#415574")
        g.rect(975 + 21 * (i % 8), 14 + 21 * (i // 8), 17, 17, color, 3)
    g.rect(0, 195, 1200, 142, "#EAF1F9")
    g.text(
        42,
        226,
        "QC 31 vs Compact    /    Experimental layout    /    Native PPL exceeds the 0.5% limit",
        20,
        MUTED,
        700,
    )
    for i, (title, key) in enumerate(
        [
            ("End-to-end throughput", "tps"),
            ("Resident KV memory", "MiB"),
            ("Native perplexity", "ppl"),
        ]
    ):
        x = 42 + 397 * i
        delta = qc[key] / compact[key] - 1
        if i:
            g.rect(x - 28, 245, 2, 74, "#CBD8E7")
        g.text(
            x,
            283,
            format(delta, "+.3%" if i == 2 else "+.2%").replace("-", "−"),
            43,
            TEAL if i < 2 else "#AC422B",
            700,
        )
        g.text(x, 316, title, 22, INK, 700)
    g.save()


def qc_pipeline():
    root = EXP / "results/qc"
    decision = json.loads((root / "decision.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    assert decision["robust"] == "31" and not summary["release_gate"]
    g = Drawing(
        "qc_pipeline",
        338,
        "Joint calibration, GPU cost optimization and independent audit",
    )
    g.text(32, 44, "Quality-constrained layout selection", 29, INK, 700)
    g.text(1166, 43, "OFFLINE SEARCH     /     NATIVE AUDIT", 18, MUTED, 700, "end")
    for j, (title, lines) in enumerate(
        [
            ("Measure", ["6 layer groups", "64 combinations", "+ GPU Tight control"]),
            (
                "Constrain",
                [
                    "PPL, KL, retrieval",
                    f"{len(summary['cuts'])} exclusion rules",
                    f"{len(decision['stable'])} layouts remain",
                ],
            ),
            ("Optimize", ["KV ≤ 60% of BF16", "Pack + 127 reads", "Select QC 31"]),
            ("Verify", ["CUDA Graph replay", "Held-out retrieval", "Keep Compact"]),
        ]
    ):
        x = 32 + 292 * j
        g.rect(x, 77, 255, 189, INK if j == 2 else "white", 11)
        g.rect(x + 18, 98, 34, 34, [BLUE, BLUE, TEAL, "#AC422B"][j], 7)
        g.text(x + 35, 122, str(j + 1), 21, "white", 700, "middle")
        g.text(x + 64, 123, title, 25, "white" if j == 2 else INK, 700)
        for k, label in enumerate(lines):
            color = (
                (MINT if k == 2 else "white") if j == 2 else (INK if k == 2 else MUTED)
            )
            g.text(x + 18, 170 + 34 * k, label, 20, color, 700 if k == 2 else 400)
        if j < 3:
            g.arrow(x + 260, 171, 26)
    g.text(
        32,
        311,
        "Measured GPU costs rank the candidates. Separate tests check whether the selected layout meets the limits.",
        20,
        MUTED,
    )
    g.save()


def architecture():
    g = Drawing(
        "architecture", 575, "Offline layout selection and streaming KV attention"
    )
    g.text(34, 46, "01    Offline selection", 28, BLUE, 700)
    g.text(
        1160,
        45,
        "One layout per layer, fixed before graph capture",
        21,
        MUTED,
        400,
        "end",
    )
    for i, (title, sub) in enumerate(
        [
            ("Measure candidates", "17 formats × 28 layers"),
            ("Solve the MILP", "Error, KV bytes, reader time"),
            ("Freeze the layout", "K bits, V bits, recent pages"),
        ]
    ):
        x = 34 + i * 390
        g.rect(x, 71, 348, 117, "white", 12)
        g.text(x + 90, 116, title, 23, INK, 700)
        g.text(x + 18, 163, sub, 21, MUTED)
        if i < 2:
            g.arrow(x + 353, 130, 30)
    for j, h in enumerate((18, 36, 26, 44, 22)):
        g.rect(54 + 11 * j, 129 - h, 8, h, BLUE if j in (1, 3) else "#93AFE9", 2)
    g.path_line("M443 87v42h52", "#8CA0B6", 2)
    g.path_line("M448 92v11h12v13h14v8h18", BLUE, 3)
    g.rect(455, 98, 10, 10, TEAL, 2)
    for i in range(3):
        for j in range(4):
            g.rect(
                832 + j * 14,
                88 + i * 15,
                11,
                11,
                (BLUE, TEAL, INK)[(i + j // 2) % 3],
                2,
            )
    g.path_line("M998 188v69m-8 -9l8 9 8 -9", BLUE)
    g.text(34, 239, "02    Runtime", 28, TEAL, 700)
    g.text(241, 239, "Stable GPU buffers across decode steps", 21, MUTED)
    g.rect(34, 268, 218, 215, "white", 12)
    for i, (name, sub) in enumerate(
        [("Prefill", "Pack history"), ("Decode", "Seal full pages")]
    ):
        g.text(55, 313 + i * 97, name, 25, INK, 700)
        g.text(55, 347 + i * 97, sub, 20, MUTED)
    g.rect(55, 370, 176, 2, "#DCE6F1")
    g.arrow(259, 376, 31)
    g.rect(299, 268, 493, 215, "#DCF5EC", 12)
    g.text(320, 312, "Paged KV cache", 26, INK, 700)
    g.text(320, 343, "256 tokens per page", 20, MUTED)
    for i in range(12):
        x = 320 + 38 * i
        if 1 <= i < 8:
            for y in (375, 391):
                g.rect(x, y, 31, 13, TEAL, 3)
        else:
            g.rect(x, 360, 31, 59, INK, 4)
    for x, s, c in [
        (320, "BF16", INK),
        (425, "Packed history", TEAL),
        (638, "BF16 tail", INK),
    ]:
        g.text(x, 456, s, 21, c, 700)
    g.arrow(800, 376, 29)
    g.rect(838, 268, 328, 215, INK, 12)
    g.text(858, 313, "CUDA Graph replay", 25, MINT, 700)
    for i, t in enumerate(
        ("Unpack in attention", "BF16 Tensor Core MMA", "Merge page outputs")
    ):
        g.text(858, 356 + 39 * i, t, 21, "white")
    g.rect(34, 506, 1132, 2, "#DBE4EF")
    g.text(34, 546, "Example layer", 20, INK, 700)
    g.text(
        210,
        546,
        "First page and rolling tail stay in BF16. Packed pages retain all 128 channels.",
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
    qc_pipeline()
    architecture()
    chart()
    typst.compile(
        str(HERE / "layers.typ"),
        output=str(OUT / "layers.svg"),
        format="svg",
        root=str(ROOT),
    )


if __name__ == "__main__":
    main()
