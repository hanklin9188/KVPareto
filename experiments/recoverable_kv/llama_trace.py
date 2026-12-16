"""Join per-step NVTX, CUDA runtime and kernel records from Nsight Systems."""

import json
import sqlite3
import sys
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).parent / "results/llama_profile"
ARMS = ("dense", "exit", "qc7")
READ = ("flash_fwd_splitkv_kernel", "_mma_base", "_attention")
FINISH = ("flash_fwd_splitkv_combine_kernel", "_finish")
GEMM = ("qkv", "out", "gate_up", "down")
SQL = """
select e.text,k.graphNodeId,k.correlationId,n.value,k.start,k.end,k.gridX,k.gridY,
       k.gridZ,k.blockX,k.blockY,k.blockZ,k.registersPerThread,k.dynamicSharedMemory
from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds n on n.id=k.shortName
join CUPTI_ACTIVITY_KIND_RUNTIME r on k.correlationId=r.correlationId
join NVTX_EVENTS e on r.globalTid=e.globalTid and r.start>=e.start and r.start<e.end
where e.text like 'llama_step_%' order by k.start
"""


def analyze(root, arm):
    meta = json.loads((root / f"{arm}_steps.json").read_text())
    steps = meta.pop("steps")
    assert meta["arm"] == arm
    db = sqlite3.connect(
        (root / f"{arm}.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    rows = defaultdict(list)
    for label, *row in db.execute(SQL):
        rows[int(label.split("_")[-1])].append(row)
    assert len(rows) == len(steps)
    assert (
        sum(map(len, rows.values()))
        == db.execute("select count(*) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    )
    db.close()
    seen = Counter()
    prefill = Counter()
    outside = Counter()
    samples = []
    resources = {}
    spec = json.loads((ROOT.parent / "llama_qc/decision.json").read_text())["layout"]
    for i, events in enumerate(steps):
        graph = [r for r in rows[i] if r[0]]
        if not graph:
            assert not any(seen[x] for x in events)
            for _, _, name, a, b, *_ in rows[i]:
                prefill[name] += b - a
        else:
            assert events and all(seen[x] for x in events)
            assert len({r[1] for r in graph}) == 1
            costs = Counter()
            readers = []
            gemms = 0
            finish = 0
            for node, _, name, a, b, *dims in rows[i]:
                if not node:
                    outside[name] += b - a
                    continue
                if name == "Kernel2":
                    assert dims[:2] == [8, (40, 24, 128, 24)[gemms % 4]]
                    key = GEMM[gemms % 4]
                    gemms += 1
                elif name in READ:
                    layer = len(readers)
                    n = spec[layer][0] if arm == "qc7" else 256
                    assert name == READ[0 if arm == "dense" else 1 if n == 256 else 2]
                    key = "read" + str(n)
                    readers.append(b - a)
                    resources.setdefault(key, [])
                    if dims not in resources[key]:
                        resources[key].append(dims)
                elif name in FINISH:
                    key = "finish"
                    finish += 1
                elif name in ("_seal", "_append", "_write", "store_kvcache_kernel"):
                    key = "write"
                else:
                    key = "other"
                costs[key] += b - a
            assert gemms == 112 and len(readers) == finish == 28
            samples.append(
                {
                    "active": len(events),
                    "ns": dict(costs),
                    "layer_ns": readers,
                    "span_ns": graph[-1][4] - graph[0][3],
                }
            )
        seen.update(events)
    assert seen == Counter({i: 128 for i in range(4)})
    assert sum(r["active"] for r in samples) == 508
    return dict(
        **meta,
        prefill_ns=dict(prefill),
        decode_outside_graph_ns=dict(outside),
        launch_shapes=resources,
        samples=samples,
    )


def summarize(data):
    assert len({(d["revision"], d["inputs"], d["gpu"]) for d in data.values()}) == 1
    result = {}
    for arm, d in data.items():
        samples = d["samples"]
        full = [s for s in samples if s["active"] == 4]
        assert len(full) == (127 if arm == "dense" else 115)

        def time(s):
            return sum(s["ns"].values()) / 1e6

        keys = sorted(set().union(*(s["ns"] for s in full)))
        breakdown = {k: mean(s["ns"][k] for s in full) / 1e6 for k in keys}
        result[arm] = {
            "count": len(samples),
            "full": len(full),
            "by_active_ms": {
                a: mean(time(s) for s in samples if s["active"] == a)
                for a in sorted({s["active"] for s in samples})
            },
            "median_ms": median(map(time, full)),
            "span_ms": mean(s["span_ns"] for s in full) / 1e6,
            "full_ms": mean(map(time, full)),
            "components_ms": breakdown,
            "mlp_ms": breakdown["gate_up"] + breakdown["down"],
            "attention_ms": fsum(
                v for k, v in breakdown.items() if k.startswith("read") or k == "finish"
            ),
            "layer_us": [mean(s["layer_ns"][i] for s in full) / 1e3 for i in range(28)],
            "prefill_ms": sum(d["prefill_ns"].values()) / 1e6,
            "graphs_ms": sum(sum(s["ns"].values()) for s in samples) / 1e6,
            "outside_ms": sum(d["decode_outside_graph_ns"].values()) / 1e6,
        }
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    if root != ROOT:
        for arm in ARMS:
            (root / f"{arm}.json").write_text(json.dumps(analyze(root, arm)) + "\n")
    result = summarize({a: json.loads((root / f"{a}.json").read_text()) for a in ARMS})
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for arm, row in result.items():
        print(arm, {k: v for k, v in row.items() if k != "layer_us"})
