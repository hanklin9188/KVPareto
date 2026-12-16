"""Audit raw host timelines. Arrival, not admission, starts each latency clock."""

import json
import sys
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).parent / "results/scale"
ARMS = ["dense", "layer", "packed", "exit", "vllm", "sglang", "trt", "qc7"]
LABELS = [
    "BF16",
    "BF16 + T × L",
    "K8/V8 + T × L",
    "K8/V8 + T × L + Exit",
    "vLLM",
    "SGLang",
    "TensorRT-LLM",
    "QC7 + T × L + Exit",
]


def trial(raw, rows):
    times = raw["times"]
    assert len(times) == len(rows) == len(raw["sent"])
    assert raw["seconds"] == max(t[-1] for t in times)
    gaps = []
    first = []
    final = []
    for events, (start, _, n), sent in zip(times, rows, raw["sent"], strict=True):
        assert len(events) == n and start <= sent <= events[0]
        assert np.isfinite(events).all() and np.all(np.diff(events) >= 0)
        gaps.extend(np.diff(events))
        first.append(events[0] - start)
        final.append(events[-1] - start)
    # Overlap measured at the API boundary. Count arrivals that begin streaming
    # after a completion while another request is still streaming.
    refill = sum(
        any(a[-1] < b[0] for a in times) and any(a[0] < b[0] < a[-1] for a in times)
        for b in times
    )
    return {
        "tps": sum(len(x) for x in times) / raw["seconds"],
        "ttft95_ms": np.percentile(first, 95) * 1000,
        "completion95_ms": np.percentile(final, 95) * 1000,
        "worst_ms": max(gaps) * 1000,
        "gap95_ms": np.percentile(gaps, 95) * 1000,
        "refills": refill,
        "good": int(
            sum(
                f <= 1.5 and max(np.diff(t)) <= 0.1
                for f, t in zip(first, times, strict=True)
            )
        ),
        "submission_lag_ms": max(
            d - r[0] for d, r in zip(raw["sent"], rows, strict=True)
        )
        * 1000,
    }


def report(root):
    trace = json.loads((root / "trace.json").read_text())
    out = {}
    model = "llama"
    data = out[model] = {}
    identity = None
    for a in ARMS:
        path = root / f"{model}_{a}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        assert (r["model"], r["arm"]) == (model, a)
        key = r["revision"], r["inputs"]
        if identity is None:
            identity = key
        assert identity == key
        res = data[a] = {}
        for k, runs in r["runs"].items():
            if len(runs) != (3 if k == "fixed" else 1):
                raise ValueError(path)
            rows = (
                [[0, 8064, 128]] * 4
                if k == "fixed"
                else [[t / (4 if k == "burst" else 1), n, m] for t, n, m in trace]
            )
            samples = [trial(run, rows) for run in runs]
            row = res[k] = {
                field: median(s[field] for s in samples) for field in samples[0]
            }
            row["worst_ms"] = max(s["worst_ms"] for s in samples)
            row["rates"] = [s["tps"] for s in samples]
            print(
                model,
                a,
                k,
                *(
                    round(row[f], 2)
                    for f in ("tps", "ttft95_ms", "worst_ms", "good", "refills")
                ),
            )
    return out


def tables(data):
    lines = [
        "# Per-engine latency and throughput",
        "",
        "[Protocol and interpretation](SCALE.md) · [Raw data](results/scale)",
        "",
        "Rates use output tokens per second. All times are milliseconds. Pass counts use the 1,500 ms first-token and 100 ms maximum-gap limits together. The last column counts overlapping starts after at least one completion.",
        "",
    ]
    model, title = "llama", "Llama 3.2-3B"
    for workload, slug in (
        ("fixed", "Four long prompts"),
        ("azure", "Azure 1×"),
        ("burst", "Azure 4×"),
    ):
        lines.extend(
            [
                f"## {title} · {slug}",
                "",
                "| Engine | tok/s | P95 first | P95 completion | P95 gap | Worst gap | Pass | Overlap |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, label in zip(ARMS, LABELS, strict=True):
            v = data[model].get(arm, {}).get(workload)
            if v is None:
                continue
            n = 4 if workload == "fixed" else 16
            lines.append(
                f"| [{label}](results/scale/{model}_{arm}.json) | {v['tps']:.2f} | {v['ttft95_ms']:.1f} | {v['completion95_ms']:.1f} | {v['gap95_ms']:.1f} | {v['worst_ms']:.1f} | {v['good']}/{n} | {v['refills']} |"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    d = report(folder)
    (folder / "summary.json").write_text(
        json.dumps(d, indent=2, allow_nan=False) + "\n"
    )
    if folder.resolve() == ROOT.resolve():
        (ROOT.parents[1] / "SCALE_TABLES.md").write_text(tables(d))
