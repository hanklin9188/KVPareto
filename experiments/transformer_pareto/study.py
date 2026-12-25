"""Controller. One fresh GPU process for each measured layout."""

import argparse
import csv
import json
import subprocess
import sys
from statistics import median

from evaluation.ablate import report
from evaluation.data import OUT
from search.choose import solve, stats
from search.menu import menu

CORE = [
    "bf16",
    "qc7",
    "prune128",
    "activation128",
    "output128",
    "qc7_output128",
    "mlp8",
    "mlp4",
    "attention8",
    "head8",
    "joint",
    "qc7_joint",
    "adaptive_output1",
    "adaptive_prune1",
    "qc7_adaptive_output1",
    "mixed8",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "search", "test", "report"])
    p.add_argument("--mode", choices=["quick", "full"], default="quick")
    p.add_argument("--batch", type=int, choices=[1, 4, 8], default=1)
    p.add_argument(
        "--suite",
        choices=["core", "all", "confirm", "factorial", "geometry"],
        default="core",
    )
    p.add_argument("--budget", type=float, default=16000)
    p.add_argument("--ttft", type=float, default=10000)
    p.add_argument("--all-test", action="store_true")
    args = p.parse_args()

    def run(*parts):
        subprocess.run([sys.executable, *parts], check=True)

    if args.stage == "prepare":
        if list(OUT.glob("*-b*")):
            raise RuntimeError("Choose a fresh OUT to recalibrate")
        run("compression/calibrate.py")
        run("compression/fit.py")
        return
    tag = f"b{args.batch}-{args.mode}"
    split = "test" if args.stage == "test" else "validation"
    folder = OUT / f"{split}-{tag}"
    choice = OUT / f"selection-{tag}.json"
    names = {
        "confirm": ["bf16", "qc7", "head8", "mlp8"],
        "factorial": ["bf16", "qc7", "mlp8", "qc7_mlp8"],
        "core": CORE,
        "geometry": ["bf16", "qc7"] + [k for k in menu() if "metric" in k],
        "all": list(menu()),
    }[args.suite]
    if split == "test":
        frozen = json.loads(choice.read_text())
        if frozen["winner"] is None:
            raise RuntimeError("No feasible validation plan")
        names = (
            frozen["names"]
            if args.all_test
            else list(dict.fromkeys(["bf16", "qc7", frozen["winner"]]))
        )
    if (
        args.stage == "search"
        and any("metric" in name for name in names)
        and not (OUT / "metric.pt").exists()
    ):
        run("compression/metric.py")
    records = {}
    for name in names:
        path = folder / f"{name}.json"
        if not path.exists() and args.stage != "report":
            print("Measuring", name, flush=True)
            run("evaluation/worker.py", name, split, str(args.batch), args.mode)
        d = json.loads(path.read_text())
        if (
            d["plan"] != menu()[name]
            or d["name"] != name
            or d["split"] != split
            or d["batch"] != args.batch
            or d["full"] != (args.mode == "full")
        ):
            raise ValueError(path)
        runs = d["runs"]
        if len(runs) != (5 if d["full"] else 1) or any(
            len(r["times"]) != args.batch or any(len(t) != 128 for t in r["times"])
            for r in runs
        ):
            raise ValueError(f"Incomplete trials {path}")
        measured = median(max(t[0] for t in r["times"]) * 1000 for r in runs)
        if measured != d["ttft_ms"]:
            raise ValueError(f"First-token timestamp mismatch {path}")
        records[name] = d
        assert d["signature"] == records["bf16"]["signature"]
        d.update(stats(d, records["bf16"]))
    report(records, folder)
    budget, ttft = (
        (args.budget, args.ttft)
        if split == "validation"
        else (frozen["budget"], frozen["ttft"])
    )
    rows = []
    for name, d in records.items():
        partner = name.removeprefix("qc7_")
        interaction = None
        if partner != name and partner in records:
            interaction = d["kl"] - records["qc7"]["kl"] - records[partner]["kl"]
        rows.append(
            dict(
                **{
                    k: d[k]
                    for k in (
                        "name",
                        "tps",
                        "decode",
                        "ttft_ms",
                        "peak_mib",
                        "kv_mib",
                        "ppl",
                        "delta_pct",
                        "kl",
                        "agreement",
                        "robust_pct",
                        "robust_kl",
                        "lost",
                    )
                },
                model_mib=d["manifest"]["model_mib"],
                hits=sum(d["hits"]),
                passes=solve({name: d}, budget, ttft) is not None,
                min_tps=min(args.batch * 128 / r["seconds"] for r in d["runs"]),
                max_tps=max(args.batch * 128 / r["seconds"] for r in d["runs"]),
                interaction_kl=interaction,
            )
        )
    with (folder / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if split == "validation":
        winner = solve(records, args.budget, args.ttft)
        decision = {
            "winner": winner,
            "names": names,
            "budget": args.budget,
            "ttft": args.ttft,
        }
        if (
            choice.exists()
            and json.loads(choice.read_text()) != decision
            and (OUT / f"test-{tag}").exists()
        ):
            raise RuntimeError("Frozen selection already evaluated, use a fresh OUT")
        choice.write_text(json.dumps(decision, indent=2))
        print("Validation winner:", winner)
    else:
        print("Frozen winner:", frozen["winner"])
        print(
            "Test constraints satisfied:",
            next(r["passes"] for r in rows if r["name"] == frozen["winner"]),
        )
    print(folder / "summary.csv")


if __name__ == "__main__":
    main()
