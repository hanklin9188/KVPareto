"""Llama runtime comparison. Draw only measured rows."""

from live_figures import BLUE, INK, MUTED, PAPER, TEAL, Panel
from scale_report import ARMS, LABELS, ROOT, report


def panel(data, dynamic):
    p = Panel(680 if dynamic else 700)
    p.rect(0, 0, 1200, 108, INK, 15)
    p.rect(0, 83, 1200, 25, INK)
    p.label(
        34,
        48,
        "Continuous batching   /   Azure arrivals"
        if dynamic
        else "Llama 3.2-3B   /   Four long prompts",
        34,
        "white",
        True,
    )
    caption = (
        "16 requests   ·   1,284 output tokens   ·   One replay per rate"
        if dynamic
        else "8,064 in + 128 out each   ·   Three timed batches per engine"
    )
    p.label(35, 83, caption, 20, "#c8d7ea")
    p.label(1165, 46, "RTX 4080 SUPER", 23, "white", True, "end")
    p.label(1165, 81, "BF16 weights   /   greedy", 18, "#c8d7ea", False, "end")
    arms = [1, 3, 4, 5, 6] if dynamic else list(range(7))
    metric = "burst" if dynamic else "fixed"
    span = max(d[metric]["tps"] for d in data.values() if metric in d)
    p.label(35, 152, "Engine / KV", 19, MUTED, True)
    p.label(332, 152, "4× output tok/s" if dynamic else "Output tok/s", 19, MUTED, True)
    p.label(
        875, 152, "4× P95 first" if dynamic else "P95 first", 19, MUTED, True, "end"
    )
    p.label(
        1160,
        152,
        "Pass at 1×  /  4×" if dynamic else "Worst gap",
        19,
        MUTED,
        True,
        "end",
    )
    for j, i in enumerate(arms):
        d = data.get(ARMS[i], {})
        y = 199 + j * (78 if dynamic else 61)
        c = [MUTED, BLUE, TEAL, TEAL, INK, INK, INK][i]
        p.rect(20, y - 27, 1160, 55, "#e0f5ee" if i == 3 else PAPER, 9)
        p.label(35, y + 8, LABELS[i], 21, c, i == 3)
        if metric not in d:
            p.label(332, y + 8, "Unavailable", 18, MUTED)
            continue
        v = d[metric]
        p.rect(332, y - 11, 238 * v["tps"] / span, 23, c, 4)
        p.label(677, y + 8, f"{v['tps']:.2f}", 23, c, True, "end")
        p.label(875, y + 8, f"{v['ttft95_ms'] / 1000:.2f} s", 22, INK, False, "end")
        label = (
            f"{d['azure']['good']}/16   /   {v['good']}/16"
            if dynamic
            else f"{v['worst_ms']:,.1f} ms"
        )
        p.label(1160, y + 8, label, 22, INK, False, "end")
    notes = (
        [
            "A pass requires the first token within 1.5 s and every subsequent gap within 100 ms.",
            "4× compresses arrival intervals only. Token counts come from Azure, content from WikiText-2.",
        ]
        if dynamic
        else [
            "T × L interleaves prefill and decode. Exit skips idle slots. The bottom three rows use official BF16 engines.",
            "Rates and first-token P95 are medians. Worst gap spans all three timed runs.",
        ]
    )
    for i, note in enumerate(notes):
        p.label(35, (590 if dynamic else 636) + i * 34, note, 19, MUTED)
    p.save("scale-trace" if dynamic else "scale-fixed")


if __name__ == "__main__":
    data = report(ROOT)["llama"]
    panel(data, False)
    panel(data, True)
