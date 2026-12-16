import json
from pathlib import Path
from statistics import median

data = json.loads(Path(__file__).with_name("routing_results.json").read_text())


def times(rows):
    return [round(median(v for r in rows for v in r[key]), 2) for key in ("graph_hot", "graph_flushed")]


for layer, result in data["layers"].items():
    tests = result["tests"]
    print(layer, tests[0]["memory"], tests[0]["extra_bytes"])
    print("flash", times([t["flash_us"] for t in tests]))
    for rows in zip(*(t["records"] for t in tests)):
        relative = (sum(r["squared_error"] for r in rows)/sum(r["dense_energy"] for r in rows))**.5
        print(rows[0]["mode"], rows[0]["budget"], round(100*relative, 3),
              times([r["us"] for r in rows]), [round(r["relative_error"]*100, 3) for r in rows])
