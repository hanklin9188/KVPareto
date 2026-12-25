"""Audit steady decode windows and worker allocation high-water marks."""

import csv
import hashlib
import itertools
import json
import sys
from bisect import bisect_right
from pathlib import Path
from statistics import median

from flagship import ARMS, NATIVE
from flagship_report import BATCHES, LABELS, read, save
from flagship_report import ROOT as FIXED

ROOT = FIXED.parent / "residency"
MIB = 2**20
STEPS = 64
SKIP = 6


def window(run):
    # No new arrivals. After the last first token, every prompt has completed prefill.
    times = run["times"]
    assert times and all(
        len(t) == 128 and all(x <= y for x, y in itertools.pairwise(t)) for t in times
    )
    ready = max(t[0] for t in times)
    offsets = [bisect_right(t, ready) for t in times]
    tails = [t[i:] for t, i in zip(times, offsets, strict=True)]
    active = [i for i, row in enumerate(tails) if len(row) > SKIP + STEPS]
    if not active:
        raise ValueError("No uninterrupted decode window")
    start = max(tails[i][SKIP - 1] for i in active)
    end = max(tails[i][SKIP + STEPS - 1] for i in active)
    if not ready < start < end or any(
        times[i][-1] >= start for i in range(len(times)) if i not in active
    ):
        raise ValueError("Active set changed")
    if any(times[i][-1] <= end for i in active):
        raise ValueError("A request finished in the window")
    return {
        "active": len(active),
        "ready": ready,
        "start": start,
        "end": end,
        "tokens": len(active) * STEPS,
        "tps": len(active) * STEPS / (end - start),
    }


def audit(data, prior, capture_root=FIXED):
    b = data["batch"]
    arm = data["arm"]
    assert (arm, b) == (prior["arm"], prior["batch"])
    assert data["inputs"] == prior["inputs"]
    assert all(len(r["times"]) == b for r in data["runs"] + prior["runs"])
    assert len(data["runs"]) == len(prior["runs"]) == 5
    steady = [window(r) for r in prior["runs"]]
    repeat = [window(r) for r in data["runs"]]
    counts = {s["active"] for s in steady + repeat}
    if len(counts) != 1:
        raise ValueError((arm, b, counts))
    active = counts.pop()
    rows = data["runs"]
    kv = data["kv"]
    pool = sum(kv["storage_bytes"])
    assert pool > 0
    for r in rows:
        assert r["samples"] > 100 and 0 < r["sample_mean_ms"] <= r["max_poll_ms"]
        assert all(
            x <= y for x, y in zip(r["initial_bytes"], r["peak_bytes"], strict=True)
        )
        assert 0 < r["peak_bytes"][0] <= r["peak_bytes"][1]
    if arm in NATIVE:
        # The native cache is fully preallocated, one slot per concurrent sequence.
        assert active == b
        allocated = pool
        assert pool / MIB == read(capture_root / f"capture_{arm}_{b}.json")["cache_mib"]
    else:
        totals = {r["blocks"][1] for r in rows}
        if len(totals) != 1:
            raise ValueError((arm, b, totals))
        total = totals.pop()
        used = max(r["blocks"][0] for r in rows)
        assert 0 < used <= total
        if arm == "trt" and "quota" in kv:
            assert total == kv["capacity"] and len(kv["block_widths"]) == 28
            stride = sum(kv["block_widths"])
            assert stride * total <= pool == kv["quota"]
        elif arm == "sglang":
            # SGLang allocator units here are token slots, excluding padding.
            stride = kv["token_bytes"]
        else:
            assert pool % total == 0, (arm, b, pool, total)
            stride = pool // total
        allocated = used * stride
        assert allocated <= pool
    rates = [s["tps"] for s in steady]
    short_gaps = [r["peak_mib"] for r in rows if r["max_poll_ms"] <= 10]
    return {
        "active": active,
        "pure_tps": median(rates) if b == active else None,
        "tail_tps": median(rates),
        "low": min(rates),
        "high": max(rates),
        "repeat_tps": median(r["tps"] for r in repeat),
        "trials_max_gap_le_10ms": len(short_gaps),
        "device_peak_le_10ms_mib": max(short_gaps, default=None),
        "device_peak_mib": max(r["peak_mib"] for r in rows),
        "allocated_peak_mib": max(r["peak_bytes"][0] for r in rows) / MIB,
        "reserved_peak_mib": max(r["peak_bytes"][1] for r in rows) / MIB,
        "kv_pool_mib": pool / MIB,
        "kv_active_mib": allocated / MIB,
        "interval_ms": median(r["sample_mean_ms"] for r in rows),
        "worst_interval_ms": max(r["max_poll_ms"] for r in rows),
        "samples": sum(r["samples"] for r in rows),
    }


def generate(src=None):
    if src is not None:
        ids = read(src / "llama.ids")
    result = {}
    raw = {}
    for arm in ARMS:
        result[arm] = {}
        for b in BATCHES:
            tag = f"{arm}_{b}"
            prior = read(FIXED / f"{tag}.json")
            if "status" in prior:
                assert prior["status"] == "OOM"
                if src is not None:
                    assert "MemoryError: Need" in (src / tag / "log").read_text()
                result[arm][str(b)] = {"status": "OOM"}
                continue
            if src is not None:
                if not (src / tag / "ok").exists():
                    raise ValueError(f"Missing memory pass for {tag}")
                data = read(src / tag / "data.json")
                data["inputs"] = hashlib.sha256(
                    json.dumps(ids[: 8064 * b]).encode()
                ).hexdigest()
                raw[tag] = data
            else:
                data = read(ROOT / f"{tag}.json")
            result[arm][str(b)] = audit(data, prior)
    ROOT.mkdir(exist_ok=True)
    for tag, d in raw.items():
        (ROOT / f"{tag}.json").write_text(json.dumps(d, allow_nan=False) + "\n")
    save(ROOT / "summary.json", result)
    records = [
        dict(engine=LABELS[a], batch=b, **result[a][str(b)])
        for a in ARMS
        for b in BATCHES
    ]
    with (ROOT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for d in records for k in d)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(records)
    return result


if __name__ == "__main__":
    generate(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
