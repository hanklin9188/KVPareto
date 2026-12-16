"""Validate native selection and matched cross-model quality trials, without a GPU."""

import math
import sys
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from adaptive_study import monotone_certificate
from native_loop import choose, evaluate, read, save
from qc_solve import COUNT, FULL, LIMITS, design

ROOT = Path(__file__).parent / "results/loop"


def native(root=ROOT):
    d = read(ROOT.parent / "qc/decision.json")
    table = design()
    lock = read(root / "locked.json")
    split = "validation"

    def record(key):
        row = read(root / split / f"run_{key}.json")
        assert row["key"] == key and row["split"] == split
        bench = row["bench"]
        assert bench["capture_s"] > 0 and (bench["batch"], bench["length"]) == (4, 8192)
        assert bench["kv_bytes"] == (FULL if key == "dense" else table[key]["bytes"])
        assert len(bench["samples"]) == 4
        for field, v in bench["median"].items():
            assert v == median(s[field] for s in bench["samples"][1:])
        assert len(row["blocks"]) == 2
        for b in row["blocks"]:
            assert np.shape(b["token_kl"]) == (4, 128) and np.isclose(
                np.mean(b["token_kl"]), b["kl"]
            )
        return row

    def score(key):
        return evaluate(record(key), record("dense"), record("0"))

    winner, trace = choose(table, d, score)
    assert lock == {"winner": winner, "trace": trace}
    assert winner is not None
    extra = []
    if (root / "reserve.json").exists():
        alt, attempts = choose(table, d, score, 0.0016)
        assert read(root / "reserve.json") == {"winner": alt, "trace": attempts}
        if alt is not None:
            extra.append(alt)
    result = {}
    hashes = set()
    splits = ["validation", "test"]
    if extra and (root / "confirm").is_dir():
        splits.append("confirm")
    for split in splits:
        rows = {}
        keys = ["dense", "0", winner, *extra]
        if split == "confirm":
            keys = ["dense", "0", *extra]
        if split == "test":
            keys.append(d["robust"])
        for k in dict.fromkeys(keys):
            row = record(k)
            bench = row["bench"]
            if k == "dense":
                hashes.update(b["hash"] for b in row["blocks"])
            limits = score(k)
            rows[k] = {
                **bench["median"],
                "MiB": bench["kv_bytes"] / 2**20,
                "ppl": math.sqrt(math.prod(b["ppl"] for b in row["blocks"])),
                "kl": np.mean([b["kl"] for b in row["blocks"]]),
                "worst_ppl_pct": math.expm1(limits[0]) * 100,
                "worst_kl": limits[1],
                "language_pass": bool(np.all(limits <= LIMITS[:2])),
            }
        result[split] = rows
    assert len(hashes) == 2 * len(splits)
    rows = result["test"]
    result["vs_dense_pct"] = {
        k: 100 * (rows[winner][k] / rows["dense"][k] - 1)
        for k in ("tps", "decode_tps", "MiB", "ppl")
    }
    result["selection"] = {"primary": winner, "reserve": extra}
    return result


def layer_counts(n):
    group = np.arange(n) * 6 // n
    return ((np.arange(COUNT)[:, None] >> group) & 1).sum(axis=1)


def allocate(valid, layers):
    # One-hot MILP over three families. Primary objective is payload bits saved.
    saved = np.concatenate([layer_counts(layers) * gain for gain in (16, 20, 24)])
    ids = np.arange(len(saved))
    cost = ids - len(ids) * saved
    res = milp(
        cost,
        integrality=np.ones(len(ids)),
        bounds=Bounds(0, valid.astype(int)),
        constraints=LinearConstraint(np.ones(len(ids)), 1, 1),
    )
    if not res.success:
        raise ValueError(res.message)
    k = int(res.x.argmax())
    assert valid[k] and cost[k] == cost[valid].min()
    return k


def measurements(rows):
    assert len(rows) == 4
    x = np.array(
        [r["scores"]["8"] + r["scores"]["4"] + r["scores"]["44"] for r in rows]
    )
    assert x.shape == (4, 192, 2) and np.isfinite(x).all()
    assert np.array_equal(x[:, 0], x[:, 64])
    assert np.array_equal(x[:, 0], x[:, 128])
    x[:, :, 0] -= x[:, 0:1, 0].copy()
    return x


def trial(data, stress):
    for field in ("arch", "snapshot", "layers"):
        assert data[field] == stress[field]
    for split in ("validation", "test"):
        for a, b in zip(data[split], stress[split], strict=True):
            assert a["hash"] == b["hash"]
            a["scores"]["44"] = b["scores"]["44"]
    assert len({r["hash"] for s in ("validation", "test") for r in data[s]}) == 8
    cal = measurements(data["validation"])
    eligible = (cal.mean(0) <= LIMITS[:2]).all(axis=1)
    n = data["layers"]
    choice = allocate(eligible, n)
    test = measurements(data["test"])

    def describe(idx):
        kb, bits = [(8, 8), (8, 4), (4, 4)][idx // 64]
        mask = idx % 64
        metrics = test[:, idx, :].mean(0)
        return {
            "k_bits": kb,
            "v_bits": bits,
            "mask": mask,
            "layers_changed": int(layer_counts(n)[mask]),
            "ideal_payload_saving_pct": 100
            * 0.75
            * layer_counts(n)[mask]
            / n
            * (32 - kb - bits)
            / 32,
            "ppl_pct": 100 * math.expm1(metrics[0]),
            "kl": metrics[1],
            "mean_pass": bool((metrics <= LIMITS[:2]).all()),
            "blocks_pass": int((test[:, idx, :] <= LIMITS[:2]).all(axis=1).sum()),
        }

    curves = {}
    for bits, start in (("8/8", 0), ("8/4", 64), ("4/4", 128)):
        y = eligible[start : start + 64]
        curves[bits] = {
            "valid": int(y.sum()),
            "min_edits": len(monotone_certificate(2 * y.astype(int) - 1)["edits"]),
        }
    return {
        "n_layers": n,
        "calibration": curves,
        "selected": describe(choice),
        "all_8": describe(63),
        "all_8_4": describe(127),
        "all_4_4": describe(191),
        "bf16_ppl": math.exp(np.mean([r["scores"]["8"][0][0] for r in data["test"]])),
    }


def retrieval_stats(root, key):
    from report_qc import upper

    ref = read(ROOT.parent / "qc/test.json")["retrieval"]
    rows = read(root / "retrieval.json") if key not in ref[0]["answers"] else ref
    assert len(rows) == len(ref) == 128 and len({r["hash"] for r in rows}) == 128
    eligible = hits = 0
    lost = []
    for r, c in zip(rows, ref, strict=True):
        assert all(r[f] == c[f] for f in ("hash", "gold", "index"))
        correct = r["answers"][key] == c["gold"]
        hits += int(correct)
        if c["answers"]["0"] == c["gold"]:
            eligible += 1
            if not correct:
                lost.append(r["index"])
    return {
        "hits": hits,
        "lost": lost,
        "eligible": eligible,
        "risk": len(lost) / eligible,
        "upper95": upper(len(lost), eligible),
    }


def report(root=ROOT):
    result = {
        "native": native(root),
        "models": {
            k: trial(
                read(root / "transfer" / f"{k}.json"),
                read(root / "transfer" / f"{k}-stress.json"),
            )
            for k in ("qwen", "llama", "smol")
        },
    }
    selected = result["native"]["selection"]
    result["retrieval"] = {
        key: retrieval_stats(root, key)
        for key in [selected["primary"], *selected["reserve"]]
    }
    save(root / "summary.json", result)


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
