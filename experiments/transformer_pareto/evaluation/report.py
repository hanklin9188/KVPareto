"""Create a human-readable report after the frozen test, without loading the model."""

import csv
import json
import sys
from pathlib import Path


def report(root, tag):
    selection = json.loads((root / f"selection-{tag}.json").read_text())
    name = selection["winner"]
    lines = [
        f"# Llama 3.2-3B · {tag}",
        "",
        f"Validation selected **{name}**. Limits are {selection['budget']} MiB of live PyTorch allocations and {selection['ttft']} ms for the last first token.",
        "",
    ]
    for split in ("validation", "test"):
        path = root / f"{split}-{tag}"
        with (path / "summary.csv").open() as f:
            rows = list(csv.DictReader(f))
        result = next(r for r in rows if r["name"] == name)
        lines.extend(
            [
                f"## {split.title()}",
                "",
                "Selected configuration "
                + ("passed" if result["passes"] == "True" else "failed")
                + " the measured constraints.",
                "",
                f"[CSV]({path.name}/summary.csv) · [Paired changes]({path.name}/contrasts.csv)",
                "",
                "| Plan | E2E tok/s | Decode tok/s | TTFT ms | Peak MiB | PPL change | KL | Hits | Pass |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for r in rows:
            values = [
                f"{float(r[k]):.{n}f}"
                for k, n in [
                    ("tps", 2),
                    ("decode", 2),
                    ("ttft_ms", 1),
                    ("peak_mib", 1),
                    ("delta_pct", 3),
                    ("kl", 6),
                ]
            ]
            values[4] += "%"
            lines.append(
                "| " + " | ".join([r["name"], *values, r["hits"], r["passes"]]) + " |"
            )
        lines.append("")
    (root / f"report-{tag}.md").write_text("\n".join(lines))


if __name__ == "__main__":
    report(Path(sys.argv[1]), sys.argv[2])
