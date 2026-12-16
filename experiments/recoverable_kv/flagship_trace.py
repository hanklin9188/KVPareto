"""Nsight Systems run kept separate from all latency trials."""

import json
import sqlite3
import sys
from pathlib import Path
from statistics import mean, median

from flagship import NATIVE, ROOT, engine, replay


def capture(arm, b):
    import torch

    ids = json.loads((ROOT / "llama.ids").read_text())[: 8064 * b]
    rows = [[0, 8064, 128]] * b
    e = engine(arm, b)
    info = {}
    if arm in NATIVE:
        runner = e.e.model_runner
        if arm == "dense":
            size = runner.kv_cache.nbytes
        else:
            windows = [
                m.window for m in runner.model.modules() if hasattr(m, "k_cache")
            ]
            assert len(windows) == 28
            size = sum(
                w.reader.cache.memory()["persistent_cache_bytes"] for w in windows
            )
        info["cache_mib"] = size / 2**20
    replay(e, rows, ids)
    with torch.cuda.nvtx.range("flagship_trial"):
        run = replay(e, rows, ids)
    if arm == "sglang":
        # Shutdown kills the scheduler child. Drive its last partial CUPTI
        # buffers out with extra GPU work strictly outside the NVTX range.
        replay(e, [[0, 1024, 512]], ids)
    info.update(arm=arm, batch=b, output_hash=run["hash"])
    (ROOT / f"capture_{arm}_{b}.json").write_text(json.dumps(info) + "\n")
    if hasattr(e, "close"):
        e.close()


def analyze(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    [(start, end)] = db.execute(
        "select start,end from NVTX_EVENTS where text='flagship_trial'"
    )
    count, total, first, last = db.execute(
        """select count(*),sum(end-start),min(start),max(end) from CUPTI_ACTIVITY_KIND_KERNEL
        where start>=? and end<=?""",
        (start, end),
    ).fetchone()
    if not count:
        raise ValueError("No GPU activities under timed range")
    # A missing tail can still leave thousands of otherwise plausible kernels.
    if first - start > 50_000_000 or end - last > 50_000_000:
        raise ValueError(
            f"Check trace coverage before publishing: {first - start}, {end - last} ns"
        )
    samples = db.execute(
        """select globalPid, correlationId,count(*),sum(end-start),max(end)-min(start)
        from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and end<=? and graphNodeId>0
        group by globalPid,correlationId order by min(start)""",
        (start, end),
    ).fetchall()
    db.close()
    if any(r[1] == 0 for r in samples):
        raise ValueError("Graph launch correlation missing")
    out = path.with_suffix(".json")
    info = json.loads(out.read_text())
    if info["arm"] in NATIVE:
        expect = 127 + (
            4 * (info["batch"] - 1) if info["arm"] in ("exit", "qc7") else 0
        )
        assert len(samples) == expect, (len(samples), expect)
    info.update(
        boundary_ns=[first - start, end - last],
        kernel_count=count,
        kernel_ms=total / 1e6,
        graph_launches=len(samples),
        graph_time_ms=sum(r[4] for r in samples) / 1e6,
        graph_median_ms=median(r[4] for r in samples) / 1e6 if samples else None,
        graph_mean_ms=mean(r[4] for r in samples) / 1e6 if samples else None,
        graph_nodes_kernel_span_ns=[list(r[2:]) for r in samples],
    )
    out.write_text(json.dumps(info) + "\n")
    print(info["arm"], info["batch"], count, len(samples), info["graph_median_ms"])


if __name__ == "__main__":
    if len(sys.argv) == 2:
        analyze(Path(sys.argv[1]))
    else:
        capture(sys.argv[1], int(sys.argv[2]))
