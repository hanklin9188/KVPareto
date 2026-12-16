"""Audit native runs. Aggregate medians across fresh processes for the primary comparison."""

import json
import sys
from math import isclose
from pathlib import Path
from statistics import median

from report_selective import summarize


def compare(root):
    offline = summarize(root)
    assert offline == json.loads((root / "summary.json").read_text())

    def read(folder, name):
        return json.loads((folder / (name + ".json")).read_text())

    result = {}
    raw = root / "native"
    for name in offline:
        q = read(raw, "native_8192_" + name)
        assert q["hash"] == read(raw, "native_8192_dense")["hash"]
        assert q["mode"] == name
        rows = []
        for p in (
            [raw, raw / "round2", raw / "round3"]
            if name in ("compact", "select3")
            else [raw]
        ):
            run = read(p, "serving_8192_4_" + name)
            assert (run["mode"], run["length"], run["batch"]) == (name, 8192, 4)
            assert len(run["samples"]) == 4 and run["capture_s"] > 0
            for sample in run["samples"]:
                assert isclose(sample["tps"] * sample["total_s"], 512)
                assert isclose(sample["decode_tps"] * sample["tpot_ms"], 4000)
            for k, v in run["median"].items():
                assert isclose(v, median(s[k] for s in run["samples"][1:]))
            rows.append(run)
        assert len({x["kv_bytes"] for x in rows}) == 1
        result[name] = {
            "kv_MiB": rows[0]["kv_bytes"] / 2**20,
            "scratch_MiB": rows[0]["reader_workspace_bytes"] / 2**20,
            "peak_MiB": median(r["peak_allocated"] / 2**20 for r in rows),
            "ppl": q["ppl"],
            "kl": q["kl"],
            "agreement": q["agreement"],
            "runs": [r["median"] for r in rows],
            "median": {
                k: median(r["median"][k] for r in rows) for k in rows[0]["median"]
            },
        }
    return result


def plot(root, result, path):
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"svg.hashsalt": "select-kv", "font.size": 10, "text.color": "#172940"}
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.20, top=0.69, wspace=0.44)
    fig.text(
        0.025, 0.88, "Selective aggregation   /   Serving cost", size=18, weight="bold"
    )
    fig.text(
        0.025,
        0.78,
        "Qwen3-0.6B     ·     RTX 4080 SUPER     ·     8K × batch 4     ·     3 process medians per layout",
    )
    for ax, metric, title in zip(
        axes,
        ["pack_ms", "decode_tps", "tps"],
        ["Pack  /  ms", "Decode  /  tok·s⁻¹", "End to end  /  tok·s⁻¹"],
        strict=True,
    ):
        ax.spines[:].set_visible(False)
        ax.set_title(title, weight="bold", loc="left")
        ax.set_yticks([1, 0], ["Compact", "Select 3"])
        ax.tick_params(length=0)
        ax.set_ylim(-0.5, 1.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3e9f2")
        for y, name, color in [(1, "compact", "#6683a9"), (0, "select3", "#007867")]:
            value = result[name]["median"][metric]
            ax.barh(y, value, 0.45, color=color)
            ax.scatter(
                [x[metric] for x in result[name]["runs"]],
                [y + 0.31] * 3,
                s=14,
                color=color,
            )
            ax.text(
                value + result["select3"]["median"][metric] * 0.035,
                y,
                f"{value:.1f}",
                va="center",
                weight="bold",
            )
        ax.set_xlim(
            0, max(result[n]["median"][metric] for n in ("compact", "select3")) * 1.32
        )
    fig.savefig(path, metadata={"Date": None})
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = compare(root)
    print(json.dumps(result, indent=2, allow_nan=False))
    if len(sys.argv) > 2:
        plot(root, result, Path(sys.argv[2]))
