"""Render mean per-replay times from the three checked Nsight Systems traces."""

import json

from live_figures import BLUE, INK, MUTED, PAPER, TEAL, Panel
from llama_trace import ARMS, ROOT


def draw(rows):
    p = Panel(660)
    p.rect(0, 0, 1200, 105, INK, 14)
    p.rect(0, 80, 1200, 25, INK)
    p.label(34, 48, "Llama 3.2-3B   /   Decode cost", 35, "white", True)
    p.label(
        35,
        82,
        "RTX 4080 SUPER   /   4 active requests   /   8,064 in + 128 out",
        19,
        "#c8d7ea",
    )
    p.label(1165, 49, "Nsight Systems", 24, "white", True, "end")
    p.label(1165, 82, "Mean kernel time per graph replay", 19, "#c8d7ea", False, "end")
    colors = [BLUE, "#7853a2", TEAL, "#bccbd8"]
    for x, title, c in zip(
        [226, 390, 668, 950],
        ["MLP", "QKV + output", "KV read + reduce", "Other"],
        colors,
        strict=True,
    ):
        p.rect(x, 132, 18, 18, c, 3)
        p.label(x + 26, 148, title, 19, INK, True)
    for i, (a, name) in enumerate(zip(ARMS, ["BF16", "K8/V8", "QC7"], strict=True)):
        r = rows[a]
        y = 174 + 65 * i
        p.label(36, y + 31, name, 24, INK, True)
        x = 226
        v = r["components_ms"]
        parts = [r["mlp_ms"], v["qkv"] + v["out"], r["attention_ms"]]
        for val, c in zip(parts + [r["full_ms"] - sum(parts)], colors, strict=True):
            w = 54 * val
            p.rect(x, y, w, 46, c)
            if w > 60:
                p.label(x + w / 2, y + 31, f"{val:.2f}", 21, "white", True, "middle")
            x += w
        p.label(x + 14, y + 31, f"{r['full_ms']:.2f} ms", 21, INK, True)
    p.rect(27, 385, 1146, 202, PAPER, 12)
    p.label(48, 423, "KV reader time by layer", 24, INK, True)
    p.label(1148, 422, "µs per call   /   lower is faster", 18, MUTED, False, "end")
    for y, v in [(455, 120), (550, 60)]:
        p.label(115, y + 6, str(v), 16, MUTED, False, "end")
        p.rect(128, y, 1006, 1, "#c7d3e1")
    for a, c in [("qc7", TEAL), ("exit", BLUE)]:
        pts = [
            (136 + 36 * i, 550 - (t - 60) * 95 / 60)
            for i, t in enumerate(rows[a]["layer_us"])
        ]
        coords = " ".join(f"{x},{y:.2f}" for x, y in pts)
        p.items.append(
            f'<polyline fill="none" stroke="{c}" stroke-width="3" points="{coords}"/>'
        )
        for i, (x, y) in enumerate(pts):
            if a == "qc7":
                p.label(x, 574, str(i), 15, MUTED, False, "middle")
            if a == "qc7" and y > 475:
                p.rect(x - 4, y - 4, 8, 8, c, 4)
    p.label(49, 494, "K8/V8", 17, BLUE, True)
    p.label(49, 522, "QC7", 17, TEAL, True)
    p.label(
        35,
        628,
        "Graph kernels only. Prefill, sampling and host overhead are excluded. The layer plot excludes the final reduction.",
        18,
        MUTED,
    )
    p.save("llama-profile")


if __name__ == "__main__":
    draw(json.loads((ROOT / "summary.json").read_text()))
