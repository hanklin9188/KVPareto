"""Generate a prefill-free decode comparison and separate allocator measurements."""

from flagship_figure import COLOR
from flagship_report import ARMS, BATCHES, LABELS, read
from live_figures import INK, MUTED, PAPER, Panel
from residency_report import ROOT


def figure(data):
    p = Panel(795)
    p.rect(0, 0, 1200, 110, INK, 15)
    p.rect(0, 85, 1200, 25, INK)
    p.label(33, 49, "Llama 3.2-3B   /   Decode only", 34, "white", True)
    p.label(
        35,
        85,
        "RTX 4080 SUPER   /   8,064 prompt tokens   /   64 decode steps",
        19,
        "#c8d7ea",
    )
    p.label(1165, 49, "Output tok/s", 26, "white", True, "end")
    p.label(
        1165, 85, "Median of five runs at full concurrency", 18, "#c8d7ea", False, "end"
    )
    p.label(35, 156, "Configuration", 20, MUTED, True)
    for j, b in enumerate(BATCHES):
        p.label(382 + 226 * j, 156, f"Batch {b}", 20, MUTED, True, "middle")
    top = max(data[a][str(b)].get("pure_tps") or 0 for a in ARMS for b in BATCHES)
    for i, a in enumerate(ARMS):
        y = 179 + 58 * i + 12 * (i > 0) + 12 * (i > 4)
        if i in (1, 5):
            p.rect(26, y - 10, 1148, 2, "#d2dfea")
        p.label(35, y + 32, LABELS[a], 20, COLOR[a], True)
        for j, b in enumerate(BATCHES):
            x = 282 + j * 226
            r = data[a][str(b)]
            p.rect(x, y, 202, 48, PAPER, 7)
            if not r.get("pure_tps"):
                note = "OOM" if "status" in r else f"Queued · {r['active']} active"
                p.label(x + 101, y + 31, note, 17, MUTED, True, "middle")
                continue
            v = r["pure_tps"]
            p.rect(x + 7, y + 17, 99 * v / top, 15, COLOR[a], 3)
            p.label(x + 192, y + 32, f"{v:.2f}", 20, INK, True, "end")
    p.label(
        35,
        750,
        "Timing begins six steps after the last first token. The active set stays fixed for the entire window.",
        18,
        INK,
    )
    p.label(
        35,
        778,
        "Queued configurations have fewer active requests than submitted. Their final-wave rates appear in the tables.",
        18,
        MUTED,
    )
    p.save("residency")


def tables(data):
    lines = [
        "# Llama 3.2-3B · Decode and memory measurements",
        "",
        "[Protocol](RESIDENCY.md) · [CSV](results/residency/summary.csv) · [JSON](results/residency/summary.json) · [End-to-end study](FLAGSHIP.md)",
        "",
        "Decode is the median rate over five 64-step windows. The repeat uses independent runs with allocation probes enabled. A smaller active count identifies a final wave. Memory columns show the highest reading across the five instrumented runs in MiB.",
        "",
    ]
    for b in BATCHES:
        lines.extend(
            [
                f"## Batch {b}",
                "",
                "| Engine | Active | Full decode tok/s | Final wave tok/s | Range | Repeat tok/s |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for a in ARMS:
            r = data[a][str(b)]
            name = f"[{LABELS[a]}](results/flagship/{a}_{b}.json)"
            if "status" in r:
                lines.append(f"| {name} | OOM | — | — | — | — |")
                continue
            speed = f"{r['tail_tps']:.2f}"
            full, tail = (speed, "—") if b == r["active"] else ("—", speed)
            lines.append(
                f"| {name} | {r['active']} | {full} | {tail} | {r['low']:.2f}–{r['high']:.2f} | {r['repeat_tps']:.2f} |"
            )
        lines.extend(
            [
                "",
                "| Engine | Device peak | Torch allocated | Torch reserved | KV pool | Peak assigned KV | Poll mean ms | Max interval ms |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for a in ARMS:
            r = data[a][str(b)]
            if "status" in r:
                lines.append(f"| {LABELS[a]} | OOM | — | — | — | — | — | — |")
                continue
            name = f"[{LABELS[a]}](results/residency/{a}_{b}.json)"
            lines.append(
                f"| {name} | {r['device_peak_mib']:.1f} | {r['allocated_peak_mib']:.1f} | {r['reserved_peak_mib']:.1f} | {r['kv_pool_mib']:.2f} | {r['kv_active_mib']:.2f} | {r['interval_ms']:.2f} | {r['worst_interval_ms']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    data = read(ROOT / "summary.json")
    figure(data)
    (ROOT.parents[1] / "RESIDENCY_TABLES.md").write_text(tables(data))
