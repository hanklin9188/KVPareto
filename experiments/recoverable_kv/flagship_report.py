"""Audit each streaming trial before aggregating. Rebuild results from JSON only."""

import csv
import json
import re
import sys
import tempfile
from pathlib import Path
from statistics import median

import numpy as np

from flagship import ARMS
from scale_report import trial

ROOT = Path(__file__).parent / "results/flagship"
LABELS = dict(
    zip(
        ARMS,
        (
            "BF16 CUDA Graph",
            "K8/V8 Offline",
            "QC7 Offline",
            "K8/V8 Interactive",
            "QC7 Interactive",
            "vLLM BF16",
            "vLLM FP8 KV",
            "TensorRT-LLM",
            "SGLang",
        ),
        strict=True,
    )
)
BATCHES = (1, 4, 8, 12)


def metrics(run, b):
    value = trial(run, [[0, 8064, 128]] * b)
    times = np.array(run["times"])
    first = times[:, 0]
    value.update(
        decode=b * 127 / (run["seconds"] - min(first)),
        ttft_ms=1000 * np.mean(first),
        tpot_ms=1000 * np.mean((times[:, -1] - first) / 127),
        peak_mib=run["peak_mib"],
        slo_pct=100 * value["good"] / b,
        good_rps=value["good"] / run["seconds"],
        good_tps=128 * value["good"] / run["seconds"],
        first_after_finish=int(np.sum(first >= min(times[:, -1]))),
    )
    assert np.isfinite(list(value.values())).all()
    return value


def summarize(d):
    b = d["batch"]
    assert len(d["warmup"]) == 2 and len(d["runs"]) == 5
    stats = [metrics(r, b) for r in d["runs"]]
    result = {k: median(r[k] for r in stats) for k in stats[0]}
    result.update(
        max_gap_ms=max(s["worst_ms"] for s in stats),
        max_mib=max(s["peak_mib"] for s in stats),
        low=min(s["tps"] for s in stats),
        high=max(s["tps"] for s in stats),
        outputs=len({r["hash"] for r in d["runs"]}),
    )
    return result


def read(p):
    return json.loads(p.read_text())


def save(p, d):
    p.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def kv(arm, b):
    if arm in ("k_off", "exit", "q_off", "qc7"):
        plan = read(ROOT.parent / "llama_qc/decision.json")
        mask = "0" if arm in ("exit", "k_off") else plan["winner"]
        return plan["costs"][mask]["bytes"] * b / 4 / 2**20
    return b * (448 if arm == "fp8" else 896)


def collect(src, dest):
    """Publish only complete cohorts, hashes and timing records. Keep prompts and logits local."""
    dest.mkdir(parents=True, exist_ok=True)
    for a in ARMS:
        q = src / f"quality_{a}.json"
        (dest / q.name).write_bytes(q.read_bytes())
        for b in BATCHES:
            tag = f"{a}_{b}"
            log = src / f"{tag}.log"
            if not log.exists():
                raise FileNotFoundError(log)
            text = log.read_text(errors="replace")
            p = dest / f"{tag}.json"
            if not (src / f"{tag}.ok").exists():
                err = re.search(
                    r"MemoryError: Need (\d+) blocks, budget permits (\d+)", text
                )
                if err:
                    save(p, {"arm": a, "batch": b, "status": "OOM", "detail": err[0]})
                elif (
                    "CUDA out of memory" in text or "CUDA error: out of memory" in text
                ):
                    save(
                        p,
                        {
                            "arm": a,
                            "batch": b,
                            "status": "OOM",
                            "detail": "CUDA out of memory",
                        },
                    )
                else:
                    raise ValueError(f"Unclassified failure in {log}")
                continue
            d = read(src / p.name)
            if a in ("fp8", "vllm"):
                m = re.search(r"GPU KV cache size: ([\d,]+) tokens", text)
                if m:
                    d["pool_tokens"] = int(m[1].replace(",", ""))
            summarize(d)
            p.write_text(json.dumps(d) + "\n")
            profile = src / f"capture_{tag}.json"
            if (src / f"capture_{tag}.ok").exists():
                (dest / profile.name).write_bytes(profile.read_bytes())


def audit(root):
    results = {}
    revisions = set()
    targets = set()
    inputs = {b: set() for b in BATCHES}
    for a in ARMS:
        q = read(root / f"quality_{a}.json")
        assert q["arm"] == a and len(q["per_token"]) == q["positions"] == 512
        values = np.mean(q["per_token"], axis=0)
        np.testing.assert_allclose(
            [np.exp(values[0]), *values[1:]], [q["ppl"], q["kl"], q["top1"]]
        )
        targets.add(q["target_hash"])
        results[a] = {"quality": {k: q[k] for k in ("ppl", "kl", "top1")}}
        for b in BATCHES:
            tag = f"{a}_{b}"
            d = read(root / f"{tag}.json")
            assert d["arm"] == a and d["batch"] == b
            if "status" in d:
                results[a][str(b)] = {k: d[k] for k in ("status", "detail")}
                continue
            r = summarize(d)
            revisions.add(d["revision"])
            inputs[b].add(d["inputs"])
            r["kv_mib"] = kv(a, b)
            if "pool_tokens" in d:
                r["pool_mib"] = d["pool_tokens"] * kv(a, 1) / 8192
            cap = read(root / f"capture_{tag}.json")
            assert cap["arm"] == a and cap["batch"] == b
            assert all(0 <= t <= 50_000_000 for t in cap["boundary_ns"])
            spans = [s[2] for s in cap["graph_nodes_kernel_span_ns"]]
            assert len(spans) == cap["graph_launches"]
            assert sum(spans) / 1e6 == cap["graph_time_ms"]
            if spans:
                assert median(spans) / 1e6 == cap["graph_median_ms"]
            if "cache_mib" in cap:
                assert abs(cap["cache_mib"] - r["kv_mib"]) < 1e-6
                r["pool_mib"] = cap["cache_mib"]
            r["profile_match"] = cap["output_hash"] in {
                run["hash"] for run in d["runs"]
            }
            for k in (
                "kernel_ms",
                "graph_launches",
                "graph_time_ms",
                "graph_median_ms",
            ):
                r[k] = cap[k]
            results[a][str(b)] = r
    assert len(revisions) == len(targets) == 1 and all(
        len(x) == 1 for x in inputs.values()
    )
    return results


def export(data):
    save(ROOT / "summary.json", data)
    records = []
    for a in ARMS:
        quality = {"serial_" + k: v for k, v in data[a]["quality"].items()}
        for b in BATCHES:
            row = {
                "engine": LABELS[a],
                "batch": b,
                "status": "ok",
                **data[a][str(b)],
                **quality,
            }
            records.append(row)
    with (ROOT / "summary.csv").open("w", newline="") as stream:
        columns = list(dict.fromkeys(k for row in records for k in row))
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            collect(Path(sys.argv[1]), dest)
            audit(dest)
            ROOT.mkdir(parents=True, exist_ok=True)
            for file in dest.iterdir():
                (ROOT / file.name).write_bytes(file.read_bytes())
    export(audit(ROOT))
