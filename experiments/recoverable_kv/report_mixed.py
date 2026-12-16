"""Validate and print the released measurements with only the standard library."""

import json
import math
import sys
from pathlib import Path
from statistics import mean, median

MODES = ("dense", "vonly", "mixed")


def report(path):
    def get(name):
        return json.loads((path / (name + ".json")).read_text())

    allocation = get("allocation")
    actual = get("checkpoint/allocation")
    for field in ("plan", "key_bits", "value_bits"):
        assert len(actual[field]) == 28 and actual[field] == allocation[field]
    candidates = get("candidates")["rows"]
    selected = []
    for i, row in enumerate(candidates):
        chosen = [
            x
            for x in row
            if (x["opt"], x["k"], x["v"])
            == (actual["plan"][i], actual["key_bits"][i], actual["value_bits"][i])
        ]
        assert len(chosen) == 1
        selected.extend(chosen)
    for key, label in (("bytes", "capacity"), ("us", "reader")):
        ratio = sum(x[key] for x in selected) / sum(r[0][key] for r in candidates)
        assert ratio <= allocation[label + "_limit"] and math.isclose(
            ratio, allocation[label + "_ratio"]
        )
        print(label, ratio)
    texts = {mode: get("ppl_" + mode) for mode in (*MODES, "metric")}
    for corpus, ref in texts["dense"].items():
        values = []
        for reports in texts.values():
            r = reports[corpus]
            assert ref["hashes"] == r["hashes"] and ref["counts"] == r["counts"]
            assert sum(r["counts"]) == r["count"]
            ppl = math.exp(sum(r["nll"]) / r["count"])
            assert math.isclose(ppl, r["ppl"])
            values.append(ppl)
        print(corpus, ref["count"], dict(zip(texts, values, strict=True)))
    h = get("hellaswag")
    assert h["total"] == 10042 and h["max_length"] <= 512
    print("HellaSwag", h)
    long = {mode: get("long_" + mode) for mode in MODES}
    for task, ref in long["dense"].items():
        assert len(ref) == (45 if task == "needle" else 24)
        for result in long.values():
            assert [r["hash"] for r in ref] == [r["hash"] for r in result[task]]
        print(
            task,
            len(ref),
            [mean(row["score"] for row in d[task]) for d in long.values()],
        )
    for length in (2048, 8192, 16352):
        print(
            "needle",
            length,
            [
                sum(row["score"] for row in d["needle"] if row["length"] == length)
                for d in long.values()
            ],
        )
    for mode in MODES:
        native = get("native_8192_" + mode)
        bench = get("serving_8192_4_" + mode)
        assert native["hash"] == get("native_8192_dense")["hash"]
        assert len(bench["samples"]) == 4
        for key, value in bench["median"].items():
            assert math.isclose(value, median(row[key] for row in bench["samples"][1:]))
        print(
            mode,
            bench["kv_bytes"] / 2**20,
            bench["median"],
            native["ppl"],
            native["kl"],
            native["agreement"],
        )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
