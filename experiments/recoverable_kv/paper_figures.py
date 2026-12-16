"""Rebuild the Llama findings from committed measurements, without a GPU."""

import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import StrMethodFormatter
from matplotlib.transforms import Bbox

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "assets/research/findings"
INK = "#172d43"
GRAY = "#495e73"
TEAL = "#00766b"
BLUE = "#2355ac"
GRID = "#dce4e9"
B = [1, 4, 8, 12]


def read(name):
    return json.loads((HERE / "results" / (name + ".json")).read_text())


F = read("flagship/summary")
R = read("residency/summary")
P = read("llama_profile/summary")
Q = read("llama_qc/summary")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "svg.fonttype": "none",
        "svg.hashsalt": "kvpareto-findings",
        "pdf.fonttype": 42,
    }
)


def frame(num, title, detail, left=0.117, bottom=0.20, right=0.94):
    fig = plt.figure(figsize=(9, 4.6), facecolor="white")
    fig.text(0.045, 0.906, f"Fig. {num}", weight="bold", color=TEAL, size=14)
    fig.text(0.144, 0.906, title, weight="bold", size=15)
    fig.text(0.045, 0.825, detail, size=10.5, color=GRAY)
    ax = fig.add_axes([left, bottom, right - left, 0.739 - bottom])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    return fig, ax


ARMS = ("dense", "q_off", "qc7", "vllm", "fp8", "trt", "sglang")
NAMES = (
    "BF16 Graph",
    "QC7 Offline",
    "QC7 Interactive",
    "vLLM BF16",
    "vLLM FP8 KV",
    "TensorRT-LLM",
    "SGLang",
)
PALETTE = (GRAY, TEAL, BLUE, "#8551bd", "#c9500b", "#956810", "#bc3765")


def scaling(num, title, detail, key, unit, limit, ticks):
    gap = key == "max_gap_ms"
    decode = key == "pure_tps"
    data = F if gap else R
    at = "12" if gap else "8"
    fig, ax = frame(num, title, detail, right=0.595)
    ax.set(xlim=(0.6, 12.4), ylim=(0, limit), xticks=B, yticks=ticks)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", color=GRID)
    ax.set_xlabel("Submitted batch size", labelpad=9)
    ax.set_ylabel(unit, labelpad=9)
    fig.text(0.687, 0.718, "Configuration", color=GRAY, weight="bold", size=10)
    fig.text(
        0.968, 0.718, f"Batch {at}", ha="right", color=GRAY, weight="bold", size=10
    )
    for j, (arm, label, c) in enumerate(zip(ARMS, NAMES, PALETTE, strict=True)):
        rows = data[arm]
        vals = [rows[str(b)].get(key) for b in B]
        if decode:
            assert all(
                (v is None) == (rows[str(b)].get("active") != b)
                for b, v in zip(B, vals, strict=True)
            )
        opts = {
            "color": c,
            "ls": ["--", "-", "-", ":", "--", "-.", ":"][j],
            "marker": "oDs^vPX"[j],
            "lw": 2.5 if j in (1, 2) else 1.7,
            "ms": [8, 8, 6, 7, 6, 6, 5][j],
            "mfc": "white" if j in (0, 2, 4) else c,
            "mew": 1.4,
        }
        ax.plot(B, vals, **opts)
        y = 0.646 - 0.073 * j
        ax.plot(
            [0.63, 0.667],
            [y, y],
            transform=fig.transFigure,
            clip_on=False,
            markevery=[1],
            **opts,
        )
        fig.text(0.687, y, label, va="center", size=10.3)
        v = rows[at].get(key)
        txt = (
            ("OOM" if arm == "dense" else "Queue")
            if v is None
            else (f"{v:.2f}" if decode else f"{v:,.0f}")
        )
        fig.text(
            0.968, y, txt, va="center", ha="right", color=c, weight="bold", size=10.3
        )
    return fig


def comparison(num, title, detail, key, unit, limits, precision):
    fig, ax = frame(num, title, detail, left=0.23, right=0.84)
    ax.grid(axis="x", color=GRID)
    for i, (a, c) in enumerate(zip(ARMS, PALETTE, strict=True)):
        v = F[a]["quality" if key == "ppl" else "4"][key]
        ax.scatter(v, i, color=c, s=62, zorder=4)
        ax.text(
            1.04,
            i,
            f"{v:.{precision}f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            weight="bold",
            color=c,
        )
    ax.set(ylim=(6.65, -0.65), xlim=limits, yticks=range(7), yticklabels=NAMES)
    ax.set_xlabel(unit, labelpad=9)
    return fig


def quality():
    rows = read("llama_qc/test")["wiki"]
    key = str(Q["mask"])
    diff = [w["scores"][key]["nll"] - w["scores"]["bf16"]["nll"] for w in rows]
    delta = 100 * math.expm1(sum(diff) / len(rows))
    assert len(rows) == 12 and math.isclose(
        delta, 100 * (Q["held"][key]["ppl"] / Q["held"]["bf16"]["ppl"] - 1)
    )
    fig, ax = frame(
        8,
        "Perplexity change varies across held-out windows",
        "WikiText-2 test   /   128 scored positions per window   /   Positive values indicate higher perplexity",
    )
    values = [100 * math.expm1(d) for d in diff]
    ax.grid(axis="y", color=GRID)
    x = range(8, 20)
    ax.bar(x, values, width=0.58, color=TEAL)
    ax.axhline(0, lw=1, color=INK)
    ax.axhline(delta, ls="--", lw=1.6, color=BLUE)
    ax.text(
        7.55,
        delta + 0.075,
        f"Pooled  +{delta:.3f}%",
        color=BLUE,
        weight="bold",
        size=10,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )
    ax.set(
        xticks=list(x), xlim=(7.4, 19.6), ylim=(-0.8, 1.32), yticks=[-0.5, 0, 0.5, 1]
    )
    ax.set_xlabel("Test window", labelpad=9)
    ax.set_ylabel("PPL vs. BF16 (%)", labelpad=9)
    return fig


def kernels():
    fig, ax = frame(
        4,
        "QC7 reduces time spent reading and reducing KV",
        "Nsight Systems   /   Batch 4   /   Mean kernel time per full decode replay",
        left=0.231,
    )
    ax.grid(axis="x", color=GRID)
    for i, (a, c) in enumerate([("qc7", TEAL), ("dense", GRAY)]):
        v = P[a]["attention_ms"]
        ax.barh(i, v, height=0.42, color=c)
        ax.text(v + 0.095, i, f"{v:.3f}", va="center", weight="bold", color=c)
    ax.set(
        xlim=(0, 6.7),
        ylim=(-0.65, 1.65),
        yticks=[0, 1],
        yticklabels=["QC7 Interactive", "BF16 Graph"],
    )
    ax.set_xlabel("KV read and reduction (ms)", labelpad=9)
    return fig


def serving():
    fig, ax = frame(
        7,
        "QC7 Offline and vLLM FP8 have overlapping ranges",
        "Batch 12   /   Median and min–max across five runs   /   BF16 CUDA Graph exceeded its memory budget",
        left=0.236,
        right=0.86,
    )
    ax.grid(axis="x", color=GRID)
    arms = ["q_off", "fp8", "qc7", "vllm", "trt", "sglang"]
    for i, a in enumerate(arms):
        r = F[a]["12"]
        v = r["tps"]
        c = PALETTE[ARMS.index(a)]
        ax.errorbar(
            v,
            i,
            xerr=[[v - r["low"]], [r["high"] - v]],
            fmt="o",
            ms=6,
            color=c,
            elinewidth=2,
            capsize=4,
        )
        ax.text(
            1.045,
            i,
            f"{v:.2f}",
            va="center",
            color=c,
            weight="bold",
            transform=ax.get_yaxis_transform(),
        )
    ax.set(
        ylim=(5.55, -0.55),
        xlim=(109, 154),
        xticks=[110, 120, 130, 140, 150],
        yticks=range(6),
        yticklabels=[
            "QC7 Offline",
            "vLLM FP8 KV",
            "QC7 Interactive",
            "vLLM BF16",
            "TensorRT-LLM",
            "SGLang",
        ],
    )
    ax.set_xlabel("End-to-end output throughput (tok/s)", labelpad=9)
    return fig


def render():
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    OUT.mkdir(exist_ok=True, parents=True)
    assert F["dense"]["12"]["status"] == "OOM"
    figures = {
        "gap": scaling(
            1,
            "Interleaving limits long pauses as batch size grows",
            "Longest token gap across five runs   /   BF16 Graph exceeded its memory budget at batch 12",
            "max_gap_ms",
            "Worst token gap (ms)",
            8250,
            [0, 2000, 4000, 6000, 8000],
        ),
        "kv": scaling(
            2,
            "QC7 uses about half the KV capacity of BF16",
            "Reserved KV pool including unused capacity   /   QC7 Offline and Interactive overlap",
            "kv_pool_mib",
            "KV pool (MiB)",
            8500,
            [0, 2000, 4000, 6000, 8000],
        ),
        "quality": comparison(
            3,
            "Perplexity on the same 512 predictions",
            "Batch 1   /   Teacher-forced continuation   /   Lower is better",
            "ppl",
            "Perplexity",
            (5.949, 5.991),
            5,
        ),
        "kernel": kernels(),
        "decode": scaling(
            5,
            "QC7 increases steady decode throughput",
            "64 steps after prefill   /   Five-run medians   /   Curves stop at the last fully concurrent batch",
            "pure_tps",
            "Output tokens per second",
            695,
            [0, 150, 300, 450, 600],
        ),
        "replay": comparison(
            6,
            "Graph replay duration at four concurrent requests",
            "Nsight Systems   /   Median span from first kernel start to last kernel end   /   One trace per engine",
            "graph_median_ms",
            "Median GPU replay span (ms)",
            (11.8, 16.8),
            2,
        ),
        "serving": serving(),
        "windows": quality(),
    }
    captions = {
        "gap": """At batch 12, interleaving cut the worst gap by 96.98%. Throughput fell 6.26% and
P95 time to first token rose from 7.26 to 8.12 seconds.""",
        "kv": """At batch 8, QC7 reduced KV capacity by 49.54%. Sampled device memory fell 23.0%
because the GPU also stores model weights and workspaces.""",
        "quality": "QC7 measured 5.98185 PPL against 5.95281 for BF16 and 5.98702 for vLLM FP8.\nThis short common continuation does not establish a general quality ranking.",
        "replay": "At batch 4, QC7 Offline took 12.30 ms per replay versus 14.84 ms for BF16.\nvLLM FP8 had the shortest median span at 12.17 ms.",
        "windows": """Across 1,536 predictions, perplexity rose from 5.18860 to 5.20227 (+0.264%).
The pooled result uses mean negative log likelihood across the 12 windows.""",
        "kernel": """KV read and reduction time fell 46.31%. Across all kernels in a full replay, the
reduction was 17.15%. MLP projections accounted for 53.60% of QC7 kernel time.""",
        "decode": """At batch 8, throughput rose 32.5% from 354.44 to 469.65 tok/s. Measuring the
whole request, including prefill and packing, gives a 10.2% gain.""",
        "serving": """QC7 Offline reached 150.27 tok/s and vLLM FP8 reached 149.81 tok/s. The five-run
ranges overlap. vLLM BF16, TensorRT-LLM and SGLang served requests in waves.""",
    }
    with PdfPages(OUT / "findings.pdf") as pdf:
        for name, fig in figures.items():
            path = OUT / (name + ".svg")
            fig.savefig(path)
            path.write_text(
                "".join(l.rstrip() + "\n" for l in path.read_text().splitlines())
            )
            fig.text(0.045, -0.035, captions[name], size=11, va="top", linespacing=1.45)
            pdf.savefig(fig, bbox_inches=Bbox.from_extents(0, -0.8, 9, 4.6))
            plt.close(fig)


if __name__ == "__main__":
    render()
