"""Render the Llama comparison gallery from the archived measurements."""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

from flagship_report import BATCHES, LABELS, ROOT

OUT = ROOT.parents[3] / "assets/research/curves"
INK = "#122944"
GRAY = "#47617a"
GRID = "#dbe4ed"
COLORS = {
    "dense": "#50657f",
    "k_off": "#285bc9",
    "q_off": "#008474",
    "exit": "#285bc9",
    "qc7": "#008474",
    "vllm": "#8551bd",
    "fp8": "#ce550d",
    "trt": "#0778ab",
    "sglang": "#bb3765",
    "layer": "#50657f",
}
SHORT = {
    "dense": "BF16",
    "k_off": "K8/V8",
    "q_off": "QC7",
    "exit": "K8/V8",
    "qc7": "QC7",
    "vllm": "vLLM BF16",
    "fp8": "vLLM FP8",
    "trt": "TRT-LLM",
    "sglang": "SGLang",
    "layer": "BF16 + T×L",
}
GROUPS = [
    ("Offline", ["dense", "k_off", "q_off"]),
    ("Interactive", ["dense", "exit", "qc7"]),
    ("External engines", ["vllm", "fp8", "trt", "sglang"]),
]
BASE = "RTX 4080 SUPER   /   8,064 input + 128 output tokens   /   Horizontal axis shows submitted batch size"


def load(name):
    return json.loads((ROOT.parent / name / "summary.json").read_text())


F = load("flagship")
R = load("residency")
D = load("scale")["llama"]
Q = load("llama_qc")["native"]
B = list(BATCHES)
assert B == [1, 4, 8, 12]
assert set(F) == set(R) == set(LABELS)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": GRAY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "svg.fonttype": "none",
        "svg.hashsalt": "kvpareto",
        "pdf.fonttype": 42,
    }
)


def series(a, key, source=None):
    if source is not None:
        return [source[a][b][key] for b in ("azure", "burst")]
    out = []
    for b in map(str, B):
        r, f = R[a][b], F[a][b]
        if f.get("status") == "OOM":
            assert r["status"] == "OOM"
            out.append(None)
        elif key in ("pure_tps", "repeat_tps", "decode_range") and r["active"] != int(
            b
        ):
            assert r["pure_tps"] is None
            out.append(None)
        else:
            if key in ("tps_range", "decode_range"):
                record = f if key == "tps_range" else r
                out.append(record["high"] - record["low"])
            else:
                out.append((r if key in r else f)[key])
    return out


def page(title, subtitle, foot):
    fig = plt.figure(figsize=(16, 10), facecolor="white")
    fig.text(
        0.034,
        0.953,
        "KVPARETO    /    LLAMA 3.2-3B",
        weight="bold",
        color="#007967",
        size=13,
    )
    fig.text(
        0.966,
        0.953,
        "GPU SYSTEMS     /     BENCHMARKS",
        ha="right",
        size=11,
        color=GRAY,
    )
    fig.text(0.034, 0.895, title, weight="bold", size=26)
    fig.text(0.034, 0.858, subtitle, size=13, color=GRAY)
    fig.text(0.034, 0.024, foot, size=11.5, color=GRAY)
    return fig


def line(ax, x, values, a, j, hero=False):
    y = [v if v is not None else float("nan") for v in values]
    return ax.plot(
        x,
        y,
        ["-", "--", "-.", ":"][j],
        marker=["o", "s", "D", "^"][j],
        color=COLORS[a],
        lw=3 if hero else 2.5,
        ms=9 - j * 0.8,
        mew=1.8,
        mfc="white" if j < 2 else COLORS[a],
        label=LABELS.get(a, SHORT[a]),
    )[0]


def style(ax, x, limit):
    ax.set_xticks(x)
    ax.set_xlim(x[0] - 0.055 * (x[-1] - x[0]), x[-1] + 0.055 * (x[-1] - x[0]))
    ax.set_ylim(0, limit * 1.1 if limit else 1)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.tick_params(length=0, pad=6, labelsize=11)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def overview():
    fig = page(
        "Throughput and memory across batch sizes",
        BASE,
        "Five trials per point   /   Median rates and maximum sampled GPU usage   /   BF16 CUDA Graph exceeded its memory budget at batch 12.",
    )
    for i, (key, title) in enumerate(
        [
            ("tps", "End-to-end  ·  output tok/s ↑"),
            ("pure_tps", "Steady decode  ·  output tok/s ↑"),
            ("device_peak_mib", "Sampled device peak  ·  MiB ↓"),
            ("kv_pool_mib", "KV pool capacity  ·  MiB"),
        ]
    ):
        ax = fig.add_axes(
            [0.085 + 0.485 * (i % 2), 0.524 - 0.39 * (i // 2), 0.39, 0.26]
        )
        ax.set_title(title, loc="left", size=16, pad=14, weight="bold", color=INK)
        arms = ["dense", "k_off", "q_off", "fp8"]
        style(ax, B, max(v for a in arms for v in series(a, key) if v is not None))
        for j, a in enumerate(arms):
            line(ax, B, series(a, key), a, j, True)
        if not i:
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="lower center",
                bbox_to_anchor=(0.5, 0.043),
                ncol=4,
                frameon=False,
                fontsize=14,
            )
    return fig


def grid(title, metrics, note, dynamic=False):
    groups = (
        GROUPS
        if not dynamic
        else [
            ("Earlier native replay", ["layer", "exit"]),
            ("QC7 study", ["exit", "qc7"]),
            ("External engines", ["vllm", "trt", "sglang"]),
        ]
    )
    fig = page(
        title,
        BASE
        if not dynamic
        else "Azure arrivals   /   16 requests   /   One replay per rate   /   Horizontal axis shows the arrival-rate multiplier",
        note,
    )
    for row, (key, name, precision) in enumerate(metrics):
        top = 0.806 - row * 0.392
        fig.text(0.034, top, name, weight="bold", size=16)
        x = [1, 4] if dynamic else B
        data = [
            {a: series(a, key, (Q if c == 1 else D) if dynamic else None) for a in arms}
            for c, (_, arms) in enumerate(groups)
        ]
        lim = max(
            v
            for group in data
            for vals in group.values()
            for v in vals
            if v is not None
        )
        for c, ((label, arms), vals) in enumerate(zip(groups, data, strict=True)):
            left = 0.103 + c * 0.317
            ax = fig.add_axes([left, top - 0.218, 0.222, 0.169])
            style(ax, x, lim)
            if dynamic:
                ax.set_xticklabels(["1×", "4×"])
            ax.set_title(label, loc="left", color=GRAY, size=12, weight="bold", pad=6)
            for j, a in enumerate(arms):
                if key == "tail_tps":
                    line(ax, x, series(a, "pure_tps"), a, j)
                    queued = [
                        v if v != f else None
                        for v, f in zip(vals[a], series(a, "pure_tps"), strict=True)
                    ]
                    line(ax, x, queued, a, j).set_linestyle("none")
                else:
                    line(ax, x, vals[a], a, j)
                y = -0.32 - j * 0.148
                ax.text(
                    -0.078,
                    y,
                    SHORT[a],
                    color=COLORS[a],
                    weight="bold",
                    size=10.6,
                    ha="right",
                    va="center",
                    transform=ax.transAxes,
                )
                for b, v in zip(x, vals[a], strict=True):
                    s = (
                        f"{v:.{precision}f}"
                        if v is not None
                        else ("OOM" if a == "dense" else "Queue")
                    )
                    ax.text(
                        b,
                        y,
                        s,
                        color=COLORS[a] if v is not None else GRAY,
                        ha="center",
                        va="center",
                        size=10.8,
                        transform=ax.get_xaxis_transform(),
                    )
    return fig


def quality():
    fig = page(
        "Quality on a shared continuation",
        "Batch 1   /   512 teacher-forced positions   /   BF16 CUDA Graph reference",
        "One measurement per engine. Each column uses its own scale. Higher agreement and lower PPL and KL are preferable.",
    )
    for i, (k, title, p) in enumerate(
        [
            ("ppl", "Perplexity ↓", 5),
            ("kl", "KL divergence  ·  nats ↓", 6),
            ("top1", "Top-1 agreement  ·  % ↑", 2),
        ]
    ):
        ax = fig.add_axes([0.185 + i * 0.271, 0.113, 0.185, 0.64])
        ax.set_title(title, loc="left", size=15, weight="bold", color=INK, pad=17)
        ax.set_ylim(8.6, -0.6)
        ax.set_yticks(range(9), list(LABELS.values()) if not i else [""] * 9)
        ax.tick_params(length=0, pad=10, labelsize=12)
        ax.grid(color=GRID)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for j, a in enumerate(LABELS):
            v = F[a]["quality"][k] * (100 if k == "top1" else 1)
            ax.scatter(v, j, s=115, color=COLORS[a])
            ax.text(
                1.05,
                j,
                f"{v:.{p}f}",
                va="center",
                color=COLORS[a],
                size=12,
                transform=ax.get_yaxis_transform(),
            )
        ax.xaxis.set_major_locator(MaxNLocator(4))
    return fig


FIX = "BF16 CUDA Graph is repeated for reference. OOM marks a rejected batch. Each row shares one vertical scale across panels."
SLO = "A request qualifies with first token within 1.5 s and every token gap within 100 ms. Overlapping lines share the values shown below each panel."
AZ = "Separate Azure replays. The earlier study and QC7 study each measured their own K8/V8 baseline. All native curves here use token × layer scheduling."
NS = "One Nsight Systems trace per completed configuration. Replay spans cover the first through last kernel. Larger submitted batches may run in waves."
PAGES = [
    (
        "throughput",
        "Throughput",
        ("tps", "End-to-end output  ·  tok/s ↑", 2),
        ("pure_tps", "Steady decode  ·  tok/s ↑", 2),
        "Queue marks a final wave with fewer active requests. Steady rates cover 64 steps after all prompts finish prefill. BF16 CUDA Graph is repeated for reference.",
    ),
    (
        "streaming",
        "Streaming and repeat measurements",
        ("decode", "Streaming including competing prefill  ·  tok/s ↑", 2),
        ("repeat_tps", "Steady decode with memory probes  ·  tok/s ↑", 2),
        "The two rows come from separate runs. Queue means full concurrency was unavailable after prefill. The original steady rates appear on the throughput page.",
    ),
    (
        "waves",
        "Concurrency and final waves",
        ("active", "Active requests during the measured window", 0),
        ("tail_tps", "Window rate at the active count above  ·  tok/s", 2),
        "Isolated points indicate queued runs. Compare rates only at matching active counts. Submitted batch size remains on the horizontal axis.",
    ),
    (
        "kv",
        "KV cache memory",
        ("kv_pool_mib", "Pool capacity  ·  MiB", 1),
        ("kv_active_mib", "Peak assigned to requests  ·  MiB", 1),
        "Allocation includes partially filled pages. Native caches reserve fixed slots. External engines can reserve spare capacity and queue requests.",
    ),
    (
        "memory",
        "GPU memory",
        ("device_peak_mib", "Device peak sampled with NVML  ·  MiB", 1),
        ("reserved_peak_mib", "Worker peak reserved by PyTorch  ·  MiB", 1),
        "Maxima over five runs. NVML can miss brief peaks. PyTorch counters exclude allocations outside its allocator. The two measures overlap.",
    ),
    (
        "allocator",
        "Worker allocations and sampling",
        ("allocated_peak_mib", "Worker peak allocated by PyTorch  ·  MiB", 1),
        ("interval_ms", "NVML mean interval per trial  ·  median across trials, ms", 3),
        "The largest observed interval was 714 ms. Restricting the analysis to runs with all observed intervals at or below 10 ms left all 35 device peaks unchanged.",
    ),
    (
        "sampling",
        "NVML sampling coverage",
        ("worst_interval_ms", "Longest interval across five trials  ·  ms", 2),
        (
            "trials_max_gap_le_10ms",
            "Trials with maximum observed spacing ≤ 10 ms  ·  out of five",
            0,
        ),
        "Short gaps can still hide transients. Worker allocation counters are independent of NVML polling.",
    ),
    (
        "first",
        "Time to first token",
        ("ttft_ms", "Mean TTFT  ·  ms ↓", 1),
        ("ttft95_ms", "P95 TTFT  ·  ms ↓", 1),
        FIX,
    ),
    (
        "latency",
        "Request and token latency",
        ("completion95_ms", "P95 completion time  ·  ms ↓", 1),
        ("tpot_ms", "Mean time per output token  ·  ms ↓", 2),
        FIX,
    ),
    (
        "gaps",
        "Token delivery",
        ("gap95_ms", "P95 token gap  ·  ms ↓", 2),
        ("max_gap_ms", "Worst token gap across five runs  ·  ms ↓", 1),
        "A short typical gap can coexist with a long pause. The lower row retains the single largest gap across the measured trials.",
    ),
    (
        "service",
        "Service targets and queuing",
        ("slo_pct", "Requests meeting both targets  ·  % ↑", 1),
        (
            "first_after_finish",
            "First deliveries after another request finished  ·  count ↓",
            0,
        ),
        SLO,
    ),
    (
        "goodput",
        "Goodput",
        ("good_rps", "Qualifying requests  ·  req/s ↑", 3),
        ("good_tps", "Qualifying output  ·  tok/s ↑", 2),
        SLO,
    ),
    (
        "gpu",
        "GPU execution time",
        ("kernel_ms", "Sum of kernel durations  ·  ms", 1),
        ("graph_time_ms", "Sum of CUDA Graph replay spans  ·  ms", 1),
        NS,
    ),
    (
        "replay",
        "CUDA Graph execution",
        ("graph_median_ms", "Median GPU replay span  ·  ms", 2),
        ("graph_launches", "Graph launches  ·  count", 0),
        NS,
    ),
    (
        "spread",
        "Five-trial variability",
        ("tps_range", "End-to-end maximum minus minimum  ·  tok/s", 2),
        ("decode_range", "Full-concurrency decode maximum minus minimum  ·  tok/s", 2),
        "Each point is the observed range across five timed trials. Queue marks a smaller final wave. These ranges do not establish statistical significance.",
    ),
    (
        "azure-rate",
        "Azure replay  /  Throughput and service",
        ("tps", "Output  ·  tok/s ↑", 2),
        ("good", "Requests meeting both targets  ·  out of 16 ↑", 0),
        AZ,
    ),
    (
        "azure-time",
        "Azure replay  /  Request latency",
        ("ttft95_ms", "P95 time to first token  ·  ms ↓", 1),
        ("completion95_ms", "P95 completion time  ·  ms ↓", 1),
        AZ,
    ),
    (
        "azure-gaps",
        "Azure replay  /  Token delivery",
        ("gap95_ms", "P95 token gap  ·  ms ↓", 2),
        ("worst_ms", "Worst token gap  ·  ms ↓", 1),
        AZ,
    ),
]


def heading(key):
    return {"kv": "KV", "gpu": "GPU", "first": "First token"}.get(
        key, key.replace("-", " ").title()
    )


def render():
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    pages = [
        ("overview", "Overview"),
        *((k, t) for k, t, *_ in PAGES if not k.startswith("azure")),
        ("quality", "Quality"),
        *((k, t) for k, t, *_ in PAGES if k.startswith("azure")),
    ]
    specs = {k: (t, (m, n), note) for k, t, m, n, note in PAGES}
    md = [
        "# KVPareto · Llama 3.2-3B comparison charts",
        "",
        "[Download the PDF](../../assets/research/curves/benchmark.pdf) · [Fixed batches](FLAGSHIP_TABLES.md) · [Decode and memory](RESIDENCY_TABLES.md) · [Azure replay](SCALE.md) · [QC7 replay](LLAMA_QC.md)",
        "",
        "At batch 8, QC7 Offline increased steady decode by **32.5%** over BF16 CUDA Graph. End-to-end throughput rose **10.2%**. vLLM FP8 had the highest full-batch decode rate at batches 8 and 12.",
        "",
        "Read each row across the three panels. BF16 CUDA Graph appears in both native panels. Each line connects measured batches only. The tables under each plot preserve overlapping values. OOM means the memory budget refused the batch. Queue marks a smaller final wave in the [decode tables](RESIDENCY_TABLES.md).",
        "",
        " · ".join(
            f"[{heading(k)}](#{heading(k).lower().replace(' ', '-')})" for k, _ in pages
        ),
        "",
    ]
    with PdfPages(OUT / "benchmark.pdf") as pdf:
        for k, title in pages:
            fig = (
                overview()
                if k == "overview"
                else quality()
                if k == "quality"
                else grid(*specs[k], dynamic=k.startswith("azure"))
            )
            svg = OUT / f"{k}.svg"
            fig.savefig(svg)
            svg.write_text(
                "".join(line.rstrip() + "\n" for line in svg.read_text().splitlines())
            )
            pdf.savefig(fig)
            plt.close(fig)
            md.extend(
                [
                    f"## {heading(k)}",
                    "",
                    f"![{title}](../../assets/research/curves/{k}.svg)",
                    "",
                ]
            )
    (ROOT.parents[1] / "CURVES.md").write_text("\n".join(md))


if __name__ == "__main__":
    render()
