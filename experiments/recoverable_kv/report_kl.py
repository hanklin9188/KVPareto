"""Recompute comparisons from captured JSON using only Python's standard library."""

import json
import math
import sys
from pathlib import Path
from statistics import mean, median

MODES = ("dense", "gradient", "kl", "kl_mma")


def main(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    scores = read("scores")["spearman"]
    print(
        "Mean within-layer Spearman",
        *[mean(c) for c in zip(*scores.values(), strict=True)],
    )
    for n in (8192, 16384):
        results = read(f"quality_{n}")
        assert results["context"] == n
        print(n, "research tps, PPL, KL, top-1, KV MiB")
        for mode in MODES:
            d = results["scores"][mode]
            assert math.isclose(median(d["samples"]), d["tps"])
            print(
                mode,
                d["tps"],
                math.exp(d["nll"]),
                d.get("kl", 0),
                d["agreement"],
                d["kv"] / 2**20,
            )
        print(
            n,
            "native init s (incl. capture), capture s, prefill s, packing ms, decode tps, total tps, change %",
        )
        for mode in MODES:
            d = read(f"serving_{n}_4_{mode}")
            assert (d["mode"], d["batch"], d["length"]) == (mode, 4, n)
            s = d["samples"][1:]
            assert len(s) == 3
            for k, v in d["median"].items():
                assert math.isclose(median(row[k] for row in s), v)
            v = d["median"]
            if mode == "dense":
                base = v["tps"]
            print(
                mode,
                d["init_s"],
                d["capture_s"],
                v["prefill_s"],
                v["pack_ms"],
                v["decode_tps"],
                v["tps"],
                100 * (v["tps"] / base - 1),
            )
    print("16K native teacher-forced PPL, KL, top-1")
    for mode in MODES:
        d = read(f"native_16384_{mode}")
        if mode == "dense":
            digest = d["hash"]
        assert d["hash"] == digest and len(d["token_kl"]) == 4
        assert all(len(row) == 128 for row in d["token_kl"])
        assert math.isclose(mean(map(mean, d["token_kl"])), d["kl"], abs_tol=1e-10)
        print(mode, d["ppl"], d["kl"], d["agreement"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
