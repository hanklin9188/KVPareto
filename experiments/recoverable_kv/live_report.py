"""Rebuild the headline numbers from warm-run timelines and full-load traces."""

import json
import sys
from pathlib import Path
from statistics import median

import numpy as np

from interleave_report import metrics

ROOT = Path(__file__).parent / "results/live"


def summarize(root):
    def read(key):
        return json.loads((root / f"{key}.json").read_text())

    def row(samples, b):
        if len(samples) != 4:
            raise ValueError("Expected one warmup and three runs")
        rows = samples[1:]
        tps = []
        for r in rows:
            t = np.array(r["times_ms"])
            if (
                t.shape != (b, 128)
                or not np.isfinite(t).all()
                or np.diff(t, axis=1).min() <= 0
                or t.min() <= 0
                or t.max() > r["seconds"] * 1000
            ):
                raise ValueError("Bad timing")
            tps.append(b * 128 / r["seconds"])
        out = {
            "tps": median(tps),
            "range": [min(tps), max(tps)],
            "peak_gib": max(r["peak"] for r in rows) / 2**30,
        }
        if b == 24:
            m = [metrics(r) for r in rows]
            out.update(
                {
                    k: median(v[k] for v in m)
                    for k in ("ttft95", "max_gap", "interactive_100")
                }
            )
            out["worst_gap"] = max(v["max_gap"] for v in m)
        if "decode_ms" in rows[0]:
            out["decode_tps"] = b * 1000 / median(r["decode_ms"] for r in rows)
        return out

    small = {k: row(read(k)["runs"], 8) for k in ("bf16", "qc7")}
    large = {k: row(v, 24) for k, v in read("live").items()}
    large["interactive"] = row(read("interactive"), 24)
    full = read("full")
    for k in full:
        if len(full[k]["ms"]) != 127:
            raise ValueError("Missing graph replays")
        large[k]["mma_ms"] = median(full[k]["ms"])
    return {
        "b8": small,
        "b24": large,
        "b8_gain_pct": 100 * (small["qc7"]["tps"] / small["bf16"]["tps"] - 1),
        "b24_gain_pct": 100 * (large["direct"]["tps"] / large["lookup"]["tps"] - 1),
        "kernel_reduction_pct": 100
        * (1 - large["direct"]["mma_ms"] / large["lookup"]["mma_ms"]),
        "interactive_throughput_cost_pct": 100
        * (1 - large["interactive"]["tps"] / large["direct"]["tps"]),
    }


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    out = summarize(root)
    (root / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out)
