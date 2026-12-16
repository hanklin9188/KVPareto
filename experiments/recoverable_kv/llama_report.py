"""Audit the frozen Llama decision, held-out quality and raw native runs on CPU."""

import json
import math
import sys
from pathlib import Path
from statistics import mean, median

from live_figures import BLUE, INK, MUTED, PAPER, TEAL, Panel
from scale_report import trial

ROOT = Path(__file__).parent / "results/llama_qc"
ARMS = ["dense", "exit", "qc7"]
COLORS = {256: BLUE, 224: TEAL, 192: "#844c9d", 128: "#994e0a"}


def report(path):
    def read(k):
        return json.loads((path / f"{k}.json").read_text())

    decision = read("decision")
    winner = decision["winner"]
    cost = decision["costs"]
    assert len(decision["worst"]) == 64
    valid = []
    for mask, (delta, kl, risk) in enumerate(decision["worst"]):
        excluded = any(mask & m == v for m, v in decision["cuts"])
        assert excluded == (delta > math.log1p(0.005) or kl > 0.002 or risk > 0.05)
        if not excluded and cost[str(mask)]["bytes"] <= 0.60 * 3584 * 2**20:
            valid.append(str(mask))
    assert valid == decision["feasible"]
    assert cost[winner]["us"] == min(cost[i]["us"] for i in valid)
    rows = read("test")
    assert len(rows["wiki"]) == 12 and len(rows["retrieval"]) == 32
    held = {}
    for key in ["bf16", "0", winner]:
        held[key] = {
            "ppl": math.exp(mean(w["scores"][key]["nll"] for w in rows["wiki"])),
            "kl": mean(w["scores"][key]["kl"] for w in rows["wiki"]),
            "hits": sum(q["answers"][key] == q["gold"] for q in rows["retrieval"]),
        }

    def paired(a, b):
        assert len(a) == len(b)
        return {
            "retained": sum(x and y for x, y in zip(a, b, strict=True)),
            "eligible": sum(a),
            "hits": sum(b),
            "total": len(a),
        }

    def hits(key):
        return [q["answers"][key] == q["gold"] for q in rows["retrieval"]]

    retention = paired(hits("0"), hits(winner))
    needles = [read("needle_" + a) for a in ARMS[1:]]
    assert [(x["gold"], x["depth"]) for x in needles[0]] == [
        (x["gold"], x["depth"]) for x in needles[1]
    ]
    needle = paired(*[[x["gold"] == x["answer"] for x in seq] for seq in needles])
    runs = {a: read("llama_" + a) for a in ARMS}
    assert len({(r["revision"], r["inputs"]) for r in runs.values()}) == 1
    native = {}
    trace = read("trace")
    for a in ARMS:
        r = runs[a]["runs"]
        assert len(r["fixed"]) == 3
        rates = [trial(x, [[0, 8064, 128]] * 4)["tps"] for x in r["fixed"]]
        native[a] = {
            "rates": rates,
            "tps": median(rates),
            "quality": read("quality_llama_" + a),
            "kv_mib": 3584
            if a == "dense"
            else cost["0" if a == "exit" else winner]["bytes"] / 2**20,
        }
        if a != "dense":
            for name, div in [("azure", 1), ("burst", 4)]:
                native[a][name] = trial(
                    r[name][0], [[t / div, n, m] for t, n, m in trace]
                )
    return {
        "mask": winner,
        "feasible": len(valid),
        "native": native,
        "held": held,
        "retrieval": retention,
        "needle": needle,
    }


def draw(summary):
    p = Panel(628)
    p.rect(0, 0, 1200, 108, INK, 15)
    p.rect(0, 80, 1200, 28, INK)
    p.label(35, 50, "Llama 3.2-3B   /   QC7", 37, "white", True)
    p.label(
        35,
        84,
        "RTX 4080 SUPER    ·    Batch 4    ·    8,064 in + 128 out",
        19,
        "#c8d7ea",
    )
    p.label(
        1162,
        47,
        f"Mask {summary['mask']}  /  {summary['feasible']} feasible plans of 64",
        24,
        "white",
        True,
        "end",
    )
    p.label(
        1162,
        82,
        "Validation constraints + measured GPU costs",
        18,
        "#c8d7ea",
        False,
        "end",
    )
    p.label(35, 150, "History vectors kept per 256-token page", 22, INK, True)
    for j, n in enumerate(COLORS):
        p.label(720 + j * 115, 150, str(n), 22, COLORS[n], True)
    layout = json.loads((ROOT / "decision.json").read_text())["layout"]
    for i, (n, _, _, _) in enumerate(layout):
        x = 35 + i * 40.5
        p.rect(x, 172, 37, 43, COLORS[n], 6)
        p.label(x + 18, 200, str(i), 17, "white", True, "middle")
    p.label(
        35,
        248,
        "Layer IDs are zero-based. Layer 4 uses K8/V4 and three extra BF16 pages. All other layers use K8/V8.",
        18,
        MUTED,
    )
    p.label(35, 305, "Configuration", 19, MUTED, True)
    p.label(345, 305, "Resident KV", 19, MUTED, True)
    for x, title in [(822, "Output tok/s"), (997, "PPL"), (1158, "KL")]:
        p.label(x, 305, title, 19, MUTED, True, "end")
    for i, a in enumerate(ARMS):
        r = summary["native"][a]
        y = 354 + i * 72
        color = [MUTED, BLUE, TEAL][i]
        p.rect(22, y - 32, 1156, 60, PAPER if i < 2 else "#e0f5ee", 10)
        p.label(
            36,
            y + 6,
            ["BF16 CUDA Graph", "Scheduled K8/V8", "Scheduled QC7"][i],
            22,
            color,
            True,
        )
        p.rect(345, y - 14, 185 * r["kv_mib"] / 3584, 23, color, 4)
        for x, value in [
            (665, f"{r['kv_mib']:,.0f} MiB"),
            (822, f"{r['tps']:.2f}"),
            (997, f"{r['quality']['ppl']:.5f}"),
            (1158, f"{r['quality']['kl']:.6f}"),
        ]:
            p.label(x, y + 6, value, 20, color, True, "end")
    p.label(
        35,
        565,
        "Throughput includes prefill, packing and decode. Each bar shows KV storage only, excluding scratch buffers.",
        18,
        INK,
    )
    p.label(
        35,
        598,
        "Three warmed runs per configuration. Quality uses a separate 512-position teacher-forced check.",
        18,
        MUTED,
    )
    p.save("llama-qc7")


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    result = report(root)
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (root / "summary.json").write_text(output)
    print(output)
    if root.resolve() == ROOT.resolve():
        draw(result)
