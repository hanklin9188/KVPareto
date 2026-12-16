"""Audit all 25 K8/V8 launches on every full-batch replay."""

import json
import sqlite3
import sys
from pathlib import Path
from statistics import median


def analyze(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    data = {}
    for name in ("lookup", "direct"):
        values = db.execute(
            """select r.correlationId,count(*),sum(k.end-k.start)/1e6
          from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds n on n.id=k.shortName
          join CUPTI_ACTIVITY_KIND_RUNTIME r on k.correlationId=r.correlationId
          join NVTX_EVENTS e on r.globalTid=e.globalTid and r.start>=e.start and r.start<e.end
          where e.text=? and n.value='_mma_base' and k.graphNodeId>0
          group by r.correlationId order by min(k.start)""",
            (name,),
        ).fetchall()
        if len(values) != 127 or any(c != 25 for _, c, _ in values):
            raise ValueError(f"Incomplete {name} trace")
        times = [v for _, _, v in values]
        data[name] = {
            "median_ms": median(times),
            "mean_ms": sum(times) / 127,
            "ms": times,
        }
    db.close()
    return data


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.with_suffix(".json").write_text(json.dumps(analyze(path), indent=2) + "\n")
