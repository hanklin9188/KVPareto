"""Compact, common-axis comparisons for GitHub. All labels use measured medians."""

import json

from flagship_report import ARMS, BATCHES, LABELS, ROOT
from live_figures import BLUE, INK, MUTED, PAPER, TEAL, Panel

COLOR = dict(
    zip(
        ARMS,
        [MUTED, BLUE, TEAL, BLUE, TEAL, "#754395", "#754395", "#754395", "#754395"],
        strict=True,
    )
)


def rates(d):
    p = Panel(803)
    p.rect(0, 0, 1200, 114, INK, 16)
    p.rect(0, 89, 1200, 25, INK)
    p.label(35, 49, "Llama 3.2-3B   /   Fixed batches", 35, "white", True)
    p.label(
        36, 86, "RTX 4080 SUPER   /   8,064 in + 128 out per request", 20, "#c8d7ea"
    )
    p.label(1160, 50, "End-to-end output tok/s", 25, "white", True, "end")
    p.label(
        1160, 86, "Median of five runs after two warmups", 18, "#c8d7ea", False, "end"
    )
    p.label(35, 157, "Configuration", 20, MUTED, True)
    best = {}
    for j, b in enumerate(BATCHES):
        best[b] = max(d[a][str(b)].get("tps", 0) for a in ARMS)
        p.label(382 + 226 * j, 157, f"Batch {b}", 20, MUTED, True, "middle")
    ceiling = max(best.values())
    for i, a in enumerate(ARMS):
        y = 180 + 58 * i + 12 * (i > 0) + 12 * (i > 4)
        if i in (1, 5):
            p.rect(26, y - 10, 1148, 2, "#d2dfea")
        p.label(35, y + 32, LABELS[a], 20, COLOR[a], True)
        for j, b in enumerate(BATCHES):
            x = 282 + j * 226
            r = d[a][str(b)]
            p.rect(x, y, 202, 48, PAPER, 7)
            if "status" in r:
                p.label(x + 101, y + 31, r["status"], 18, MUTED, True, "middle")
                continue
            v = r["tps"]
            p.rect(x + 7, y + 17, 99 * v / ceiling, 15, COLOR[a], 3)
            p.label(x + 192, y + 32, f"{v:.2f}", 20, INK, True, "end")
            if v == best[b]:
                p.items.append(
                    f'<rect x="{x}" y="{y}" width="202" height="48" rx="7" stroke="{COLOR[a]}" fill="none" stroke-width="2"/>'
                )
    p.label(
        35,
        755,
        "Bars share a zero baseline. Outlines mark the highest measured median at each batch size.",
        18,
        INK,
    )
    p.label(
        35,
        784,
        "Batch counts requests submitted together. Engines may queue requests when the KV pool fills.",
        18,
        MUTED,
    )
    p.save("flagship")


def latency(d):
    p = Panel(636)
    p.rect(0, 0, 1200, 107, INK, 14)
    p.rect(0, 80, 1200, 27, INK)
    p.label(34, 48, "Time to first token and token gaps", 32, "white", True)
    p.label(
        35,
        82,
        "Llama 3.2-3B    /    fixed arrivals    /    separate from the Azure replay",
        18,
        "#c8d7ea",
    )
    p.label(1160, 48, "Batch 4", 24, "white", True, "end")
    p.label(1160, 82, "Four prompts at time zero", 18, "#c8d7ea", False, "end")
    for x, h in [
        (35, "Configuration"),
        (294, "P95 first token (s)"),
        (624, "Worst gap (ms)"),
        (974, "SLO met"),
    ]:
        p.label(x, 151, h, 20, MUTED, True)
    rows = [d[a]["4"] for a in ARMS]
    caps = [max(r[k] for r in rows) * 1.04 for k in ("ttft95_ms", "max_gap_ms")]
    for i, (a, r) in enumerate(zip(ARMS, rows, strict=True)):
        y = 169 + 43 * i
        p.label(35, y + 24, LABELS[a], 19, COLOR[a], True)
        for x, val, cap, unit in [
            (294, r["ttft95_ms"], caps[0], 1000),
            (624, r["max_gap_ms"], caps[1], 1),
        ]:
            p.rect(x, y + 9, 207, 14, PAPER, 3)
            p.rect(x, y + 9, 207 * val / cap, 14, COLOR[a], 3)
            p.label(
                x + 286,
                y + 23,
                f"{val / unit:.2f}" if unit == 1000 else f"{val:.0f}",
                19,
                INK,
                True,
                "end",
            )
        for j in range(4):
            p.rect(974 + 26 * j, y + 6, 20, 20, TEAL if j < r["good"] else "#dbe3ea", 4)
        p.label(1142, y + 23, f"{r['good']} / 4", 19, INK, True, "end")
    p.rect(30, 565, 1140, 1, "#d2dfea")
    p.label(
        35,
        604,
        "SLO requires first token within 1.5 s and every gap within 100 ms. Worst gap spans all five runs.",
        18,
        MUTED,
    )
    p.save("flagship-latency")


def architecture():
    plan = json.loads((ROOT.parent / "llama_qc/decision.json").read_text())
    p = Panel(540)
    p.rect(0, 0, 1200, 84, INK, 14)
    p.rect(0, 64, 1200, 20, INK)
    p.label(35, 53, "KVPareto   /   Llama 3.2-3B", 32, "white", True)
    p.label(
        1165,
        50,
        "28 layers     ·     8 KV heads     ·     256 tokens per page",
        19,
        "#c8d7ea",
        False,
        "end",
    )
    for x, title, sub, lines, color in [
        (
            32,
            "01    Calibrate",
            "Choose a layout",
            [
                "Measure joint KL and PPL",
                "Price GPU kernels",
                "Solve the constrained MILP",
            ],
            BLUE,
        ),
        (
            433,
            "02    Pack KV",
            "Write history pages",
            [
                "Keep BF16 boundary pages",
                "Group selected layers",
                "Quantize keys and values",
            ],
            TEAL,
        ),
        (
            834,
            "03    Serve",
            "Replay CUDA Graph",
            [
                "Schedule prefill and decode",
                "Read packed KV in attention",
                "Skip inactive request slots",
            ],
            "#754395",
        ),
    ]:
        p.rect(x, 112, 334, 201, PAPER, 14)
        p.label(x + 20, 148, title, 21, color, True)
        p.label(x + 20, 185, sub, 25, INK, True)
        for j, t in enumerate(lines):
            p.label(x + 20, 221 + j * 31, t, 19, INK)
        if x < 800:
            p.arrow(x + 345, 213, x + 390)
    p.label(35, 357, "QC7   /   history vectors per layer", 23, INK, True)
    colors = {256: BLUE, 224: TEAL, 192: "#844c9d", 128: "#994e0a"}
    for j, (n, color) in enumerate(colors.items()):
        x = 635 + 142 * j
        p.rect(x, 339, 19, 19, color, 3)
        p.label(x + 30, 356, str(n), 21, INK, True)
    for i, (n, *_) in enumerate(plan["layout"]):
        x = 35 + 40.5 * i
        p.rect(x, 381, 37, 49, colors[n], 6)
        p.label(x + 18.5, 413, str(i), 18, "white", True, "middle")
    p.label(
        35,
        472,
        "Layer 4 uses K8/V4 and retains three additional BF16 pages. The other 27 layers use K8/V8.",
        20,
        INK,
    )
    p.label(
        35,
        508,
        "Offline prioritizes prefill. Interactive alternates prefill slices with decode for requests already generating.",
        19,
        MUTED,
    )
    p.save("flagship-architecture")


if __name__ == "__main__":
    architecture()
    rows = json.loads((ROOT / "summary.json").read_text())
    rates(rows)
    latency(rows)
