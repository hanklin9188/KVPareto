"""Rebuild the execution diagram and measured schedule comparison."""

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from unified_report import ROOT

mpl.rcParams.update(
    {"svg.hashsalt": "qc7", "svg.fonttype": "path", "font.family": "DejaVu Sans"}
)
ink = "#102944"
teal = "#007568"
blue = "#3061b3"
muted = "#506882"
rust = "#b75424"


def draw():
    report = json.loads((ROOT / "summary.json").read_text())
    rows = report["rows"]
    old = json.loads((ROOT.parent / "interleave/summary.json").read_text())
    fig = plt.figure(figsize=(12, 6.2))
    a = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(620, 0))
    a.axis("off")

    def label(x, y, s, size=11, c=ink, b=False, ha="left"):
        a.text(
            x,
            y,
            s,
            fontsize=size,
            color=c,
            weight="bold" if b else "normal",
            va="center",
            ha=ha,
        )

    def box(x, y, w, s, c):
        a.add_patch(
            FancyBboxPatch(
                (x, y - 22),
                w,
                44,
                boxstyle="round,pad=0,rounding_size=9",
                facecolor=c,
                edgecolor="none",
            )
        )
        label(x + w / 2, y, s, 10, "white", True, "center")

    def arrow(x, y, u, v):
        a.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops={"arrowstyle": "->", "lw": 1.6, "color": muted},
        )

    label(46, 38, "KVPARETO    /    QC7     +     RTX 4080 SUPER", 10, teal, True)
    label(46, 84, "Decode every 14 layers during prefill", 23, ink, True)
    label(
        46,
        136,
        "A    /    Repeat for each 4,032-token half of the prompt",
        12,
        blue,
        True,
    )
    for i, (name, color) in enumerate(
        [
            ("Layers 1–14", blue),
            ("Graph decode", teal),
            ("Layers 15–28", blue),
            ("Graph decode", teal),
        ]
    ):
        x = 46 + 290 * i
        box(x, 199, 236, name, color)
        if i < 3:
            arrow(x + 237, 199, x + 288, 199)
    label(
        46,
        255,
        "Only requests with completed prompts enter decode. Prefill resumes from the saved hidden state and residual.",
        10,
        muted,
    )
    label(46, 307, "B    /    Measured schedules", 12, blue, True)
    label(
        1154,
        307,
        "24 simultaneous requests    ·    8,064 in    /    128 out",
        10,
        muted,
        False,
        "right",
    )
    labels = [
        ("Original QC7", old["serial"]),
        ("Previous 2,016", old["quarter"]),
        ("2,016 × 28 layers", rows["split"]),
        ("4,032 × 14 layers", rows["tile"]),
    ]
    for x, t in [
        (46, "Schedule"),
        (283, "Output tok/s"),
        (624, "Worst gap · ms"),
        (817, "P95 TTFT · s"),
        (985, "Top-1 match"),
    ]:
        label(x, 355, t, 10, muted, True)
    for i, (s, r) in enumerate(labels):
        y = 397 + 44 * i
        color = muted if i < 2 else (blue if i < 3 else teal)
        if i % 2 == 0:
            a.axhspan(y - 21, y + 21, xmin=0.028, xmax=0.972, color="#f1f6fa")
        label(46, y, s, 11, ink, True)
        a.barh(y, 0.53 * r["tps"], left=283, height=15, color=color)
        label(526, y, f"{r['tps']:.1f}", 11, color, True)
        label(
            681,
            y,
            f"{r['worst_gap']:,.1f}",
            11,
            teal if r["worst_gap"] <= 100 else rust,
            True,
            "center",
        )
        label(873, y, f"{r['ttft95'] / 1000:.2f}", 11, ink, False, "center")
        label(1040, y, f"{100 * r.get('agreement', 1):.2f}%", 11, ink, False, "center")
    label(
        46,
        583,
        "Three warm runs · median rate and TTFT, worst gap. Top-1 vs QC7 at 3,072 positions. First two rows use prior runs.",
        10,
        muted,
    )
    path = ROOT.parents[3] / "assets/research/unified.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )


if __name__ == "__main__":
    draw()
