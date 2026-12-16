"""Profile per-replay attention cost at one and at varying occupancy."""

import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def capture():
    import torch

    from active_bench import load, prepare_one
    from active_graph import MODES, Active

    _, engine, ids = load()
    u = Active(engine)
    prepare_one(u, ids)
    torch.cuda.synchronize()
    with torch.cuda.profiler.profile():
        for (mode, b), graph in u.bank.items():
            with torch.cuda.nvtx.range(f"one_{mode}_{b}"):
                for _ in range(5):
                    graph.replay()
        for mode in MODES:
            u.mode = mode
            with torch.cuda.nvtx.range("tile_" + mode):
                u.run(ids, "tile")
        torch.cuda.synchronize()


def analyze(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    # Match host graph launch to its NVTX interval, then sum the 25 reader kernels.
    ranges = db.execute("""select text,start,end,globalTid from NVTX_EVENTS
                         where text like 'one_%' or text like 'tile_%' order by start""").fetchall()
    launches = db.execute("""select correlationId,start,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME
                         join StringIds on nameId=id where value like 'cudaGraphLaunch%' order by start""").fetchall()
    kernels = {
        cid: (calls, t / 1e6)
        for cid, calls, t in db.execute("""select correlationId,count(*),sum(end-start)
        from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on shortName=id
        where graphNodeId>0 and value='_mma_base' group by correlationId""")
    }
    db.close()
    if len(ranges) != 16 or len(launches) != 936 or len(kernels) != 936:
        raise ValueError("Expected 12 single-request and 4 cohort traces")
    result = {}
    for label, start, end, tid in ranges:
        rows = [
            kernels[cid]
            for cid, ts, thread in launches
            if tid == thread and start <= ts < end
        ]
        ms = [v for n, v in rows if n == 25]
        if len(ms) != len(rows) or len(ms) != (5 if label.startswith("one_") else 219):
            raise ValueError(f"Incomplete capture of {label}")
        if label.startswith("one_"):
            result[label] = {"median_ms": median(ms), "samples_ms": ms}
        else:
            active = defaultdict(list)
            for j, t in enumerate(ms, 1):
                # Four decode opportunities per prompt. First token comes from prefill.
                n = sum(1 + 4 * i <= j <= 127 + 4 * i for i in range(24))
                active[n].append(t)
            result[label] = {
                "total_ms": sum(ms),
                "mean_ms_by_active": {
                    n: sum(v) / len(v) for n, v in sorted(active.items())
                },
            }
    return result


if __name__ == "__main__":
    if len(sys.argv) == 1:
        capture()
    else:
        p = Path(sys.argv[1])
        p.with_suffix(".json").write_text(json.dumps(analyze(p), indent=2) + "\n")
