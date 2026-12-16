"""Select only configurations meeting measured cache, error, and latency budgets.

This is an offline feasibility screen over recorded snapshots, not a guarantee
on unseen queries or an online serving admission controller.
"""
import argparse
import json
from pathlib import Path


def choose(report, cache_ratio, error_limit, min_speedup, regime):
    speedup_key = f"{regime}_speedup_vs_flash"
    candidates = []
    for record in report["records"]:
        if (record["memory"]["cache_ratio"] <= cache_ratio
                and record["quality"]["block_residual_relative_rms_error"] <= error_limit
                and record[speedup_key] >= min_speedup
                and record["quality"]["local_bound_violations"] == 0):
            candidates.append(record)
    selected = min(candidates, key=lambda r: r["timing"][regime]["median_us"]) if candidates else None
    return {
        "snapshot": report["snapshot"],
        "constraints": {"max_cache_ratio": cache_ratio, "max_relative_residual_error": error_limit,
                        "min_speedup_vs_flash": min_speedup, "timing_regime": regime},
        "accepted": selected is not None,
        "policy": ({key: selected[key] for key in ("geometry", "distortion", "budget", "memory", "quality", speedup_key)}
                   if selected else None),
        "fallback": None if selected else "Keep dense FlashAttention; no measured joint win in this sweep",
        "scope": "Empirical snapshot screen only. Local error bound satisfaction is separately reported in quality; not a generation guarantee.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-cache-ratio", type=float, default=0.95)
    p.add_argument("--max-relative-error", type=float, default=0.05)
    p.add_argument("--min-speedup", type=float, default=1.05)
    p.add_argument("--regime", choices=["graph_hot", "graph_flushed"], default="graph_flushed")
    args = p.parse_args()
    if min(args.max_cache_ratio, args.min_speedup) <= 0 or args.max_relative_error < 0:
        raise ValueError("Invalid constraints")
    plans = [choose(json.loads(Path(path).read_text()), args.max_cache_ratio, args.max_relative_error,
                    args.min_speedup, args.regime) for path in args.reports]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plans, indent=2) + "\n")
    print(json.dumps(plans, indent=2))


if __name__ == "__main__":
    main()
