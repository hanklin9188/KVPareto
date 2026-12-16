"""CPU audit for the native, three-model GPU comparison."""

import sys
from pathlib import Path

import numpy as np

from portable_search import (
    CAP,
    LIMITS,
    MODES,
    NAMES,
    ROOT,
    bounds,
    decision,
    quality,
    read,
    save,
    timing,
)
from report_qc import upper

SHAPES = {"qwen": (28, 8, 128), "llama": (16, 8, 64), "smol": (32, 5, 64)}


def paired(ref, answers):
    assert len(ref) == len(answers) == 80 and len({r["hash"] for r in ref}) == 80
    eligible = hits = 0
    lost = []
    gained = []
    for i, (a, b) in enumerate(zip(ref, answers, strict=True)):
        assert a["index"] == i and all(
            a[k] == b[k] for k in ("index", "hash", "gold", "length")
        )
        assert all(1 <= v <= 5 for v in (a["answer"], a["gold"], b["answer"]))
        old = a["answer"] == a["gold"]
        new = b["answer"] == b["gold"]
        eligible += int(old)
        hits += int(new)
        if old and not new:
            lost.append(i)
        if new and not old:
            gained.append(i)
    return {
        "distinct_dense": len({a["answer"] for a in ref}),
        "distinct_compressed": len({a["answer"] for a in answers}),
        "dense": eligible,
        "hits": hits,
        "lost": lost,
        "gained": gained,
        "upper95": upper(len(lost), eligible),
    }


def audit(folder, name):
    locked = read(folder / "locked.json")
    val = folder / "validation"
    assert decision(val) == locked
    chosen = locked["stress"]["winner"]
    layers, heads, width = SHAPES[name]
    dense_bytes = 4 * 8192 * layers * heads * width * 4

    def row(split, mode, n):
        t = timing(split, mode)
        q = quality(split, mode, n)
        if mode == "dense":
            assert t["bytes"] == dense_bytes
        else:
            plan = read(split / mode / "allocation.json")
            assert (
                plan["key_bits"] == [int(mode[1])] * layers
                and plan["value_bits"] == [int(mode[3])] * layers
            )
            assert plan["delay_pages"] == [0] * layers and plan["plan"] == [7] * layers
            # BF16 edges, packed page bytes, two scale arrays and page metadata.
            page = 256 * width * (int(mode[1]) + int(mode[3])) // 8 + 4 * (width + 256)
            assert t["bytes"] == 4 * heads * layers * (
                2 * 256 * width * 4 + 30 * page + 32 * 12
            )
        return {**t, **q, "pass": bool(np.all(bounds(q, "stress") <= LIMITS))}

    grid = {m: row(val, m, 2) for m in ("dense", *MODES)}
    eligible = [
        m for m in MODES if grid[m]["pass"] and grid[m]["bytes"] <= CAP * dense_bytes
    ]
    assert chosen == min(eligible, key=lambda k: grid[k]["total_s"], default=None)
    ref = read(folder / "reference.json")
    assert ref["hash"] == grid["dense"]["batches"][0]["hash"]
    summary = {
        "winner": chosen,
        "validation": grid,
        "reference_kl": np.mean([a["hf_to_native_kl"] for a in ref["blocks"]]),
        "reference_agreement": np.mean([a["agreement"] for a in ref["blocks"]]),
    }
    if chosen is None:
        return summary
    test = folder / "test"
    baseline = row(test, "dense", 4)
    result = row(test, chosen, 4)
    assert len({r["hash"] for r in grid["dense"]["batches"] + baseline["batches"]}) == 6
    p = paired(read(test / "probe_dense.json"), read(test / f"probe_{chosen}.json"))
    lookup = paired(
        read(test / "lookup_dense.json"), read(test / f"lookup_{chosen}.json")
    )
    summary.update(
        lookup=lookup,
        dense=baseline,
        test=result,
        retrieval=p,
        delta={
            k: 100 * (result[k] / baseline[k] - 1)
            for k in ("tps", "decode_tps", "p95_ms", "bytes")
        },
        gate=bool(
            result["pass"]
            and all(
                x["upper95"] <= 0.05
                and min(x["distinct_dense"], x["distinct_compressed"]) > 1
                for x in (p, lookup)
            )
        ),
    )
    return summary


def main(root):
    results = {name: audit(root / name, name) for name in NAMES}
    save(root / "summary.json", results)
    for name, r in results.items():
        print(name, r["winner"], r.get("delta"), r.get("retrieval"), r.get("gate"))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
