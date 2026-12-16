"""Re-solve layouts and verify native GPU throughput, capacity and accuracy records."""

import json
import math
import sys
from pathlib import Path
from statistics import mean, median

from fused_layout import MODES, ROOT
from fused_plan import plans

REPEATED = ("compact", "fused_tight", "gpu_tight", "quality_tight")


def report(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    grid = read("fused_grid")
    selected = read("gpu_plans")
    assert (
        grid["hash"] == json.loads((ROOT / "full/candidates.json").read_text())["hash"]
    )
    solved = plans(grid["rows"])
    for name, p in solved.items():
        assert selected[name]["layout"] == p["layout"]
        for k, v in p.items():
            if k != "layout":
                assert math.isclose(selected[name][k], v)
    tests = [line.split() for line in (root / "kernel.txt").read_text().splitlines()]
    assert {(int(n), int(k), int(v)) for n, k, v, _ in tests} == {
        (n, k, v)
        for n in (224, 192, 128, 64, 32)
        for k, v in ((16, 16), (8, 8), (4, 8), (8, 4), (4, 4))
    }
    assert max(float(x[-1]) for x in tests) < 0.001
    blocks = read("windows")
    previous = json.loads((ROOT / "selective/windows.json").read_text())
    assert len(blocks) == 16 and [x["hash"] for x in blocks] == [
        x["hash"] for x in previous
    ]
    result = {}
    for mode in ("dense", "compact", "select3", *MODES):
        q = read("native_8192_" + mode)
        assert q["hash"] == read("native_8192_dense")["hash"] and q["mode"] == mode
        runs = []
        for prefix in ("", "r2/", "r3/") if mode in REPEATED else ("",):
            r = read(prefix + "serving_8192_4_" + mode)
            assert (r["batch"], r["length"], r["mode"], len(r["samples"])) == (
                4,
                8192,
                mode,
                4,
            )
            assert r["gpu"] == grid["gpu"] and r["capture_s"] > 0
            for s in r["samples"]:
                assert math.isclose(s["tps"] * s["total_s"], 512)
                assert math.isclose(s["decode_tps"] * s["tpot_ms"], 4000)
            for k, v in r["median"].items():
                assert math.isclose(v, median(x[k] for x in r["samples"][1:]))
            runs.append(r)
        assert len({r["kv_bytes"] for r in runs}) == 1
        if mode in selected:
            assert math.isclose(
                runs[0]["kv_bytes"] / 2**20 / 3584, selected[mode]["capacity_ratio"]
            )
        metrics = {k: median(r["median"][k] for r in runs) for k in runs[0]["median"]}
        windows = previous if mode == "select3" else blocks
        samples = [w["modes"][mode] for w in windows]
        result[mode] = {
            "kv_MiB": runs[0]["kv_bytes"] / 2**20,
            "peak_MiB": median(r["peak_allocated"] for r in runs) / 2**20,
            "native_ppl": q["ppl"],
            "native_kl": q["kl"],
            "agreement": q["agreement"],
            "window_ppl": math.exp(mean(math.log(t["ppl"]) for t in samples)),
            "window_kl": mean(t["kl"] for t in samples),
            "runs": len(runs),
            **metrics,
        }
    return result


def plot(rows, path):
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"svg.hashsalt": "fused-kv", "font.size": 10, "text.color": "#172940"}
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5))
    fig.subplots_adjust(left=0.14, right=0.975, bottom=0.13, top=0.73, wspace=0.23)
    fig.text(
        0.03,
        0.89,
        "Tight MILP   /   The price of a smaller cache",
        size=18,
        weight="bold",
    )
    fig.text(
        0.03,
        0.81,
        "Qwen3-0.6B    ·    RTX 4080 SUPER    ·    Batch 4 × 8K    ·    128 generated tokens per request",
    )
    names = ["compact", "tight", "fused_tight", "quality_tight", "gpu_tight"]
    labels = ["Compact", "Original Tight", "Fused Tight", "Quality Tight", "GPU Tight"]
    for j, (ax, key, title) in enumerate(
        zip(
            axes,
            ["kv_MiB", "tps", "window_kl"],
            [
                "KV footprint  /  MiB",
                "End to end  /  tok/s",
                "Output KL  /  16 windows",
            ],
            strict=True,
        )
    ):
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.set_yticks(range(5), labels if j == 0 else [""] * 5)
        ax.invert_yaxis()
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3e9f2")
        top = max(rows[n][key] for n in names)
        ax.set_xlim(0, top * 1.36)
        for i, name in enumerate(names):
            x = rows[name][key]
            ax.barh(
                i,
                x,
                0.56,
                color=["#667e9d", "#9baec7", "#3a659f", "#157b88", "#05705c"][i],
            )
            ax.text(
                x + top * 0.03,
                i,
                f"{x:.4f}" if j == 2 else f"{x:.1f}",
                va="center",
                weight="bold",
            )
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(l.rstrip() for l in path.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    result = report(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        plot(result, Path(sys.argv[2]))
    print(json.dumps(result, indent=2, allow_nan=False))
