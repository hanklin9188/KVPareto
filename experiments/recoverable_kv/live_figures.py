"""Deterministic, text-based SVG for the two GitHub landing pages."""

from html import escape

from live_report import ROOT, summarize

INK = "#10283f"
TEAL = "#007667"
BLUE = "#265bb3"
MUTED = "#50667c"
PAPER = "#f3f7fb"
DEST = ROOT.parents[3] / "assets/research"


class Panel:
    def __init__(self, h):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{h}" viewBox="0 0 1200 {h}" font-family="DejaVu Sans, Arial, sans-serif">'
        ]
        self.rect(0, 0, 1200, h, "white", 18)

    def rect(self, x, y, w, h, fill, r=0):
        self.items.append(
            f'<rect x="{x}" y="{y}" width="{w:.1f}" height="{h}" rx="{r}" fill="{fill}"/>'
        )

    def label(self, x, y, text, size=19, c=INK, b=False, anchor="start"):
        self.items.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if b else 400}" fill="{c}">{escape(text)}</text>'
        )

    def arrow(self, x, y, end):
        self.items.append(
            f'<path d="M{x} {y} H{end} m-8 -6 l8 6 -8 6" fill="none" stroke="{MUTED}" stroke-width="2.5"/>'
        )

    def save(self, name):
        (DEST / f"live-{name}.svg").write_text(
            "\n".join(self.items + ["</svg>"]) + "\n"
        )


def results(d):
    p = Panel(455)
    p.rect(0, 0, 1200, 108, INK, 16)
    p.rect(0, 86, 1200, 22, INK)
    p.label(35, 50, "KVPareto", 38, "white", True)
    p.label(
        36,
        84,
        "Qwen3-0.6B   /   RTX 4080 SUPER   /   8,064 in + 128 out",
        19,
        "#c8d7ea",
    )
    p.label(1162, 48, "Output tokens per second", 24, "white", True, "end")
    p.label(
        1162,
        83,
        "End to end    ·    Median of three warm runs",
        18,
        "#c8d7ea",
        False,
        "end",
    )
    for x, bs, txt, labels, keys, c in [
        (
            32,
            "b8",
            "Batch 8    /    BF16 vs QC7",
            ["BF16 graph", "QC7"],
            ["bf16", "qc7"],
            BLUE,
        ),
        (
            620,
            "b24",
            "Batch 24    /    QC7 reader",
            ["Page table", "Direct"],
            ["lookup", "direct"],
            TEAL,
        ),
    ]:
        p.rect(x, 134, 548, 247, PAPER, 16)
        p.label(x + 24, 176, txt, 23, INK, True)
        p.label(x + 24, 224, f"+{d[bs + '_gain_pct']:.2f}%", 35, c, True)
        for i, k in enumerate(keys):
            y = 252 + 54 * i
            t = d[bs][k]["tps"]
            p.label(x + 24, y + 22, labels[i], 18)
            p.rect(x + 154, y, 270, 29, "#e0e9f3", 4)
            p.rect(x + 154, y, 270 * t / 460, 29, MUTED if i == 0 else c, 4)
            p.label(x + 524, y + 22, f"{t:.2f}", 21, INK, True, "end")
    p.label(
        36,
        426,
        "Same batch size within each comparison. BF16 KV alone would require 21 GiB at batch 24.",
        20,
        MUTED,
    )
    p.save("results")


def system(d):
    p = Panel(496)
    p.label(34, 49, "From a KV page to a generated token", 30, INK, True)
    p.label(
        35,
        86,
        "QC7   /   28 layers   /   256 tokens per page   /   stable physical slots",
        19,
        MUTED,
    )
    for x, w, title, body in [
        (34, 224, "1   Prefill", "BF16 attention"),
        (
            302,
            562,
            "2   Store layer-specific KV",
            "25 layers   K8 / V8     ·     3 layers   grouped KV",
        ),
        (908, 258, "3   Graph replay", "Skip empty slots"),
    ]:
        p.rect(x, 118, w, 98, PAPER, 12)
        p.label(x + 17, 155, title, 20, INK, True)
        p.label(x + 17, 190, body, 18, MUTED)
    p.arrow(265, 167, 293)
    p.arrow(871, 167, 899)
    p.label(35, 267, "Direct addressing    /    25 K8 / V8 layers", 22, TEAL, True)
    for x, w, text, c in [
        (35, 140, "BF16", BLUE),
        (181, 430, "Packed history", TEAL),
        (617, 140, "BF16", BLUE),
    ]:
        p.rect(x, 292, w, 62, c, 7)
        p.label(x + w / 2, 331, text, 20, "white", True, "middle")
    for x, t in [
        (105, "First page"),
        (396, "Index by head and page"),
        (687, "Latest page"),
    ]:
        p.label(x, 384, t, 17, MUTED, False, "middle")
    p.arrow(773, 323, 813)
    p.rect(827, 260, 339, 137, "#e4f6f0", 14)
    p.label(850, 300, "Full batch   /   24 active", 19, TEAL, True)
    p.label(
        850,
        343,
        f"{d['b24']['lookup']['mma_ms']:.2f} → {d['b24']['direct']['mma_ms']:.2f} ms",
        26,
        INK,
        True,
    )
    p.label(850, 376, "25 attention kernels per step", 17, MUTED)
    p.rect(35, 420, 1131, 2, "#dfebf1")
    p.label(35, 465, "Offline", 20, TEAL, True)
    p.label(127, 465, "Prefill the cohort first", 19)
    p.label(510, 465, "Interactive", 20, BLUE, True)
    p.label(656, 465, "Decode every 14 layers within each 4,032-token chunk", 17)
    p.save("architecture")


if __name__ == "__main__":
    d = summarize(ROOT)
    results(d)
    system(d)
