"""Recompute matched results, check costs and print Markdown tables on CPU."""

import json
import math
import sys
from pathlib import Path
from statistics import mean, median

SEARCH = ("adaptive", "projected", "metric_full", "compact")
BASE = ("dense", "direct_k", "adaptive", "compact")
EXTRA = ("direct", "recent")


def report(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    rows = read("candidates")["rows"]
    assert len(rows) == 28 and all(len(row) == 50 for row in rows)
    for name in SEARCH:
        spec = read(name)
        saved = read(name + "/allocation")
        selected = []
        for i, row in enumerate(rows):

            def matches(x, i=i, spec=spec, saved=saved):
                return all(
                    x[key] == spec[field][i] == saved[field][i]
                    for key, field in zip(
                        ("opt", "k", "v", "delay"),
                        ("plan", "key_bits", "value_bits", "delay_pages"),
                        strict=True,
                    )
                )

            (pick,) = filter(matches, row)
            selected.append(pick)
        for unit, key in [("bytes", "capacity"), ("us", "reader")]:
            ratio = sum(x[unit] for x in selected) / sum(x[0][unit] for x in rows)
            assert ratio <= spec[key + "_limit"] and math.isclose(
                ratio, spec[key + "_ratio"]
            )
        if name in BASE:
            bench = read(f"serving_8192_4_{name}")
            assert bench["kv_bytes"] + bench["reader_workspace_bytes"] == sum(
                x["bytes"] for x in selected
            )
    held = read("full_pg")
    assert len(held["hashes"]) == len(set(held["hashes"])) == len(held["counts"]) == 16
    assert not set(held["hashes"]) & set(read("ppl_dense")["pg19"]["hashes"])
    print(
        "| PG-19 (24–39) | PPL | Δ vs BF16 (%) | Books with higher PPL /16 |\n|---|---:|---:|---:|"
    )
    dense = held["results"]["dense"]
    for mode in ("dense", *SEARCH):
        d = held["results"][mode]
        sums = list(map(sum, d["nll_512"]))
        for blocks, n in zip(d["nll_512"], held["counts"], strict=True):
            assert len(blocks) == math.ceil(n / 512)
        ppl = math.exp(sum(sums) / sum(held["counts"]))
        assert math.isclose(ppl, d["ppl"])
        worse = sum(x > sum(y) for x, y in zip(sums, dense["nll_512"], strict=True))
        print(
            f"| {mode} | {ppl:.4f} | {(ppl / dense['ppl'] - 1) * 100:+.4f} | {worse} |"
        )
    print()
    print("| Mode | WikiText-2 | C4 | PG-19 |\n|---|---:|---:|---:|")
    for mode in ("dense", "direct", "direct_k", "recent", *SEARCH):
        values = []
        for corpus, ref in read("ppl_dense").items():
            row = read("ppl_" + mode)[corpus]
            for key in ("hashes", "counts", "window", "count"):
                assert ref[key] == row[key]
            assert sum(row["counts"]) == row["count"]
            ppl = math.exp(sum(row["nll"]) / row["count"])
            assert math.isclose(ppl, row["ppl"])
            values.append(f"{ppl:.4f}")
        print("|", mode, "|", " | ".join(values), "|")
    print(
        "\n| Mode | N | B | KV MiB | Scratch MiB | TTFT ms | Pack ms | TPOT ms | P95 ms | Decode tok/s | Total tok/s | Native PPL | KL | Top-1 % |"
    )
    print("|---|" + "---:|" * 13)
    for n in (8192, 16384):
        for mode, b in [(mode, 4) for mode in (BASE + EXTRA if n == 8192 else BASE)] + (
            [("compact", 6)] if n == 8192 else []
        ):
            x = read(f"serving_{n}_{b}_{mode}")
            assert (x["mode"], x["length"], x["batch"]) == (mode, n, b)
            assert len(x["samples"]) == 4
            m = x["median"]
            for k, v in m.items():
                assert math.isclose(median(r[k] for r in x["samples"][1:]), v)
            if b == 4:
                q = read(f"native_{n}_{mode}")
                assert q["hash"] == read(f"native_{n}_dense")["hash"]
                assert math.isclose(
                    mean(map(mean, q["token_kl"])), q["kl"], abs_tol=1e-8
                )
                quality = f"{q['ppl']:.4f} | {q['kl']:.6f} | {q['agreement'] * 100:.2f}"
            else:
                quality = "— | — | —"
            nums = [
                x["kv_bytes"] / 2**20,
                x["reader_workspace_bytes"] / 2**20,
                m["prefill_s"] * 1000,
                m["pack_ms"],
                m["tpot_ms"],
                m["p95_ms"],
                m["decode_tps"],
                m["tps"],
            ]
            print(
                f"| {mode} | {n} | {b} |",
                " | ".join(f"{v:.2f}" for v in nums),
                "|",
                quality,
                "|",
            )
    print(
        "\n| Mode | HotpotQA | MultiFieldQA-en | Passage retrieval | Needle /45 |\n|---|---:|---:|---:|---:|"
    )
    for mode in ("dense", "direct_k", "adaptive", "compact"):
        values = []
        for task, ref in read("long_dense").items():
            items = read("long_" + mode)[task]
            assert len(ref) == (45 if task == "needle" else 24)
            assert [x["hash"] for x in items] == [x["hash"] for x in ref]
            scores = [x["score"] for x in items]
            values.append(
                str(int(sum(scores)))
                if task == "needle"
                else f"{100 * mean(scores):.2f}"
            )
        print("|", mode, "|", " | ".join(values), "|")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
