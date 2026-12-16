"""Audit complete timelines and render the matched CUDA Graph experiment."""

import json
import sys
from pathlib import Path
from statistics import median

from interleave_report import metrics
from live_figures import BLUE, INK, MUTED, PAPER, TEAL, Panel

ROOT = Path(__file__).parent / "results/four_way"
ARMS = ("bf16", "bf16_layer", "qc7_layer", "qc7_exit")
LABELS = ("BF16 CUDA Graph", "BF16 + T × L", "QC7 + T × L", "QC7 + T × L + Exit")
COLORS = (MUTED, BLUE, TEAL, "#855198")


def summarize(root):
    rows = {}
    for name in ARMS:
        raw = json.loads((root / f"{name}.json").read_text())
        if raw["arm"] != name or [r["seed"] for r in raw["trials"]] != [42, 43, 44, 45]:
            raise ValueError(name)
        stats = [metrics(r, 8) for r in raw["trials"][1:]]
        row = {
            k: median(m[k] for m in stats)
            for k in ("tps", "ttft95", "gap95", "interactive_100", "first_ttft")
        }
        row.update(
            worst_ms=max(m["max_gap"] for m in stats),
            peak_gib=max(m["peak_gib"] for m in stats),
            rates=[m["tps"] for m in stats],
            quality=raw["quality"],
        )
        if rows:
            row["step_pct"] = 100 * (row["tps"] / list(rows.values())[-1]["tps"] - 1)
            row["vs_bf16_pct"] = 100 * (row["tps"] / rows["bf16"]["tps"] - 1)
        rows[name] = row
    return rows


def draw(rows):
    p = Panel(562)
    p.rect(0, 0, 1200, 105, INK, 16)
    p.rect(0, 80, 1200, 25, INK)
    p.label(34, 47, "KVPareto   /   Four CUDA Graph configurations", 32, "white", True)
    p.label(
        36,
        82,
        "Qwen3-0.6B    ·    RTX 4080 SUPER    ·    Batch 8    ·    8,064 in + 128 out",
        19,
        "#c8d7ea",
    )
    p.label(1160, 47, "End to end", 23, "white", True, "end")
    p.label(1160, 81, "3 timed runs per row", 18, "#c8d7ea", False, "end")
    p.label(36, 147, "Configuration", 19, MUTED, True)
    p.label(325, 147, "Output tok/s ↑", 19, MUTED, True)
    for x, t in [(804, "P95 first ↓"), (993, "Worst gap ↓"), (1162, "Peak GiB ↓")]:
        p.label(x, 147, t, 19, MUTED, True, "end")
    for i, (row, c, label) in enumerate(
        zip(rows.values(), COLORS, LABELS, strict=True)
    ):
        y = 197 + i * 77
        p.rect(
            20,
            y - 31,
            1160,
            67,
            "#e3f5ef" if row["tps"] == max(v["tps"] for v in rows.values()) else PAPER,
            10,
        )
        p.label(36, y + 10, label, 22, c, True)
        p.rect(325, y - 10, row["tps"] * 0.6, 24, c, 4)
        p.label(650, y + 10, f"{row['tps']:.2f}", 23, c, True, "end")
        for x, t in [
            (804, f"{row['ttft95'] / 1000:.2f} s"),
            (993, f"{row['worst_ms']:,.1f} ms"),
            (1162, f"{row['peak_gib']:.2f}"),
        ]:
            p.label(x, y + 10, t, 22, INK, False, "end")
    p.label(
        36,
        503,
        "T × L  =  prefill slices of 4,032 tokens × 14 layers, interleaved with decode.    Exit  =  skip idle slots.",
        19,
        INK,
    )
    p.label(
        36,
        538,
        "Medians for rate and first token. Worst gap and peak PyTorch allocation span all three trials.",
        18,
        MUTED,
    )
    p.save("four-way")


def timeline(rows):
    p = Panel(670)
    p.rect(0, 0, 1200, 102, INK, 16)
    p.rect(0, 80, 1200, 22, INK)
    p.label(34, 44, "When does each request receive its tokens?", 31, "white", True)
    p.label(
        35,
        79,
        "One lane per request   /   One tick per output token   /   Run with median throughput in each group",
        19,
        "#c8d7ea",
    )
    for i in range(8):
        x = 290 + i * 123
        p.rect(x, 157, 1, 450, "#d0dcea", 0)
        p.label(x, 143, f"{i / 2:g} s", 18, MUTED, False, "middle")
    for i, (name, label, c) in enumerate(zip(ARMS, LABELS, COLORS, strict=True)):
        data = json.loads((ROOT / f"{name}.json").read_text())["trials"][1:]
        times = sorted(data, key=lambda t: t["seconds"])[1]["times_ms"]
        y = 171 + 114 * i
        p.label(31, y + 35, label, 21, c, True)
        p.label(31, y + 65, f"{rows[name]['tps']:.2f} tok/s", 18, MUTED)
        ticks = " ".join(
            f"M{290 + t * 0.246:.1f} {y + 11 * j}v8"
            for j, lane in enumerate(times)
            for t in lane
        )
        p.items.append(f'<path d="{ticks}" stroke="{c}" stroke-width="1.85"/>')
    p.label(
        35,
        642,
        "Time from simultaneous arrival. Long blank stretches after the first tick indicate stalled generation.",
        19,
        INK,
    )
    p.save("four-timeline")


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    rows = summarize(root)
    result = json.dumps(rows, indent=2, allow_nan=False) + "\n"
    (root / "summary.json").write_text(result)
    print(result)
    if root.resolve() == ROOT.resolve():
        draw(rows)
        timeline(rows)
