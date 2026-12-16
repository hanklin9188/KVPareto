"""Generate all matched measurements without suppressing a failed configuration."""

import json

from flagship_report import ARMS, BATCHES, LABELS, ROOT


def tables(data):
    lines = [
        "# Llama 3.2-3B · All fixed-batch measurements",
        "",
        "[Method](FLAGSHIP.md) · [JSON summary](results/flagship/summary.json) · [CSV](results/flagship/summary.csv) · [All trial records](results/flagship) · [Separate Azure study](SCALE.md)",
        "",
        "Each cell uses the median of five trial statistics after two warmups unless marked otherwise. Rates count output tokens only. TTFT and TPOT are request means within a run. Completion P95 and TTFT P95 use linear interpolation within each run. The worst gap and memory peak are maxima across the five trials. Small batches give unstable tail estimates.",
        "",
        "Streaming includes competing prefill and waits. For decode without prefill, GPU worker peaks and direct KV pool measurements, see the [separate measurements](RESIDENCY_TABLES.md). The original device readings below use 20 ms polling and some KV figures use estimates.",
        "",
        "## Teacher-forced quality",
        "",
        "Each engine uses the same 512 positions in a separate batch-one pass. KL is in nats. Top-1 is agreement with the original BF16 CUDA Graph.",
        "",
        "| Engine | PPL | KL | Top-1 |",
        "|---|---:|---:|---:|",
    ]
    for a in ARMS:
        q = data[a]["quality"]
        lines.append(
            f"| [{LABELS[a]}](results/flagship/quality_{a}.json) | {q['ppl']:.5f} | {q['kl']:.6f} | {q['top1']:.2%} |"
        )
    for b in BATCHES:
        lines += [
            "",
            f"## Batch {b}",
            "",
            "| Engine | E2E tok/s | Min–max | Streaming tok/s | TTFT ms | TTFT P95 ms | TPOT ms | Completion P95 ms | Worst gap ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for a in ARMS:
            r = data[a][str(b)]
            name = f"[{LABELS[a]}](results/flagship/{a}_{b}.json)"
            if "status" in r:
                lines.append(f"| {name} | {r['status']} | — | — | — | — | — | — | — |")
            else:
                lines.append(
                    f"| {name} | {r['tps']:.2f} | {r['low']:.2f}–{r['high']:.2f} | {r['decode']:.2f} | {r['ttft_ms']:.1f} | {r['ttft95_ms']:.1f} | {r['tpot_ms']:.2f} | {r['completion95_ms']:.1f} | {r['max_gap_ms']:.1f} |"
                )
        lines += [
            "",
            "| Engine | Peak GPU MiB | KV demand MiB | KV pool MiB | SLO met | Good req/s | Good tok/s | Late starts |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for a in ARMS:
            r = data[a][str(b)]
            name = LABELS[a]
            if "status" in r:
                lines.append(f"| {name} | {r['status']} | — | — | — | — | — | — |")
            else:
                pool = r.get("pool_mib")
                if a in ("dense", "k_off", "q_off", "exit", "qc7"):
                    pool = r["kv_mib"]
                size = f"{pool:.1f}" if pool is not None else "—"
                lines.append(
                    f"| {name} | {r['max_mib']:.1f} | {r['kv_mib']:.1f} | {size} | {r['good']}/{b} ({r['slo_pct']:.1f}%) | {r['good_rps']:.3f} | {r['good_tps']:.1f} | {r['first_after_finish']} |"
                )
        lines += [
            "",
            "| Engine | Kernel sum ms | Graph launches | Replay span sum ms | Median replay ms | Output hash matched |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for a in ARMS:
            r = data[a][str(b)]
            if "status" in r:
                lines.append(f"| {LABELS[a]} | {r['status']} | — | — | — | — |")
            else:
                name = f"[{LABELS[a]}](results/flagship/capture_{a}_{b}.json)"
                span = (
                    f"{r['graph_median_ms']:.3f}"
                    if r["graph_median_ms"] is not None
                    else "—"
                )
                lines.append(
                    f"| {name} | {r['kernel_ms']:.1f} | {r['graph_launches']} | {r['graph_time_ms']:.1f} | {span} | {'yes' if r['profile_match'] else 'no'} |"
                )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (ROOT.parents[1] / "FLAGSHIP_TABLES.md").write_text(
        tables(json.loads((ROOT / "summary.json").read_text()))
    )
