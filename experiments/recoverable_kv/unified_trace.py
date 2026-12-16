"""Attribute GPU work to the innermost NVTX range at CPU launch time."""

import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path


def attribution(db, plan):
    events = defaultdict(list)
    counts = Counter()
    for start, end, tid, name in db.execute(
        "select start,end,globalTid,text from NVTX_EVENTS where end is not null"
    ):
        if name not in (plan, "decode", "prefill", "output", "pack"):
            continue
        events[tid].extend([(start, 1, name), (end, 0, name)])
        counts[name] += 1
    if (
        counts["pack"] != 672
        or counts["output"] != 243
        or counts[plan] != 1
        or counts["prefill"] != {"tile": 48, "split": 96}[plan]
    ):
        raise ValueError(f"Incomplete trace: {counts}")
    for tid in events:
        events[tid].sort(reverse=True)
    active = defaultdict(set)
    phases = {}
    for ts, tid, cid in db.execute(
        "select start,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME order by start"
    ):
        while events[tid] and events[tid][-1][0] <= ts:
            _, enter, name = events[tid].pop()
            (active[tid].add if enter else active[tid].discard)(name)
        phases[cid] = next(
            (n for n in ("pack", "output", "decode", "prefill") if n in active[tid]),
            "other",
        )
    return counts, phases


def summarize(path):
    plan = path.stem
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    counts, phases = attribution(db, plan)
    times = Counter()
    calls = Counter()
    names = Counter()
    graph = Counter()
    reads = Counter()
    starts = {}
    for start, end, cid, node, name in db.execute(
        "select start,end,correlationId,graphNodeId,value from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on shortName=id"
    ):
        phase = "graph" if node else phases.get(cid, "unknown")
        if node:
            graph[cid] += 1
            starts[cid] = min(starts.get(cid, start), start)
            if name == "_mma_base":
                reads[cid] += end - start
        key = (phase, name)
        names[key] += end - start
        times[phase] += end - start
        calls[key] += 1
    db.close()
    if (
        not times["graph"]
        or not times["pack"]
        or not times["prefill"]
        or times["unknown"]
    ):
        raise ValueError(f"Missing CUDA activity or launch association: {times}")
    # Request i receives graph tokens on replays 4*i+1 through 4*i+127.
    if (
        len(graph) != 219
        or len(reads) != 219
        or len(set(graph.values())) != 1
        or calls["graph", "_mma_base"] != 219 * 25
    ):
        raise ValueError("Expected 219 complete QC7 graph replays")
    by_active = defaultdict(list)
    for j, cid in enumerate(sorted(graph, key=starts.get), 1):
        active = sum(1 for i in range(24) if 1 + 4 * i <= j <= 127 + 4 * i)
        by_active[active].append(reads[cid] / 1e6)
    return {
        "mma_by_active_slots": {
            n: {"replays": len(v), "mean_ms": sum(v) / len(v)}
            for n, v in sorted(by_active.items())
        },
        "plan": plan,
        "ranges": counts,
        "graph_correlations": len(graph),
        "kernel_ms": sum(times.values()) / 1e6,
        "phases_ms": {k: v / 1e6 for k, v in sorted(times.items())},
        "kernels": [
            {"phase": p, "name": n, "calls": calls[p, n], "ms": t / 1e6}
            for (p, n), t in names.most_common()
        ],
    }


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    result = [summarize(root / f"{name}.sqlite") for name in ("tile", "split")]
    (root / "nsight.json").write_text(json.dumps(result, indent=2) + "\n")
    for r in result:
        print(r["plan"], r["phases_ms"])
