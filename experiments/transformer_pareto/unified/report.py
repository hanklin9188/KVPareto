"""One portable report for every completed batch, no server required."""

import csv
import json
from html import escape
from statistics import mean

from evaluation.dashboard import SCRIPT, chart, table
from unified.layouts import label


def write(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def publish(out, batch, winner, measured, test, history):
    folder = out / "review"
    folder.mkdir(exist_ok=True)
    lines = [f"<h2>Batch {batch}</h2>"]
    win = next((v for k, v in test.items() if label(k) == winner), None)
    if win:
        base = test[()]
        lines.append(
            f"<p>驗證集選出 <b>{escape(winner)}</b>。測試門檻{'通過' if win['passes'] else '未通過'}。相對 BF16，E2E {win['tps'] / base['tps'] - 1:+.2%}，Decode {win['decode'] / base['decode'] - 1:+.2%}，峰值 {win['peak_mib'] / base['peak_mib'] - 1:+.2%}。</p>"
        )
    else:
        lines.append("<p>無可行方案。</p>")
    for field, title in [
        ("tps", "端到端吞吐 · tok/s"),
        ("decode", "穩態吞吐 · tok/s"),
        ("ttft_ms", "最後首 token 等待 · ms"),
        ("peak_mib", "PyTorch allocated 峰值 · MiB"),
    ]:
        lines.append(
            chart(
                title,
                [
                    (label(k), r[field])
                    for k, r in test.items()
                    if label(k) in {"bf16", "qc7", "mlp8", "qc7__mlp8", winner}
                ],
            )
        )
    keys = [
        "passes",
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
    ]
    for split, records in [("test", test), ("validation", measured)]:
        rows = [
            dict(name=label(k), **{f: r[f] for f in keys}) for k, r in records.items()
        ]
        write(folder / f"b{batch}-{split}.csv", rows)
        lines.append(
            f"<details open><summary>{split} · {len(rows)} 組</summary>"
            + table(["方案", *keys], [r.values() for r in rows])
            + "</details>"
        )
    rows = []
    for event in history:
        for method, p in event["predicted"].items():
            rows.append(
                {
                    "name": event["name"],
                    "source": event["source"],
                    "method": method,
                    "observed": event["observed"],
                    "prediction": p["robust_kl"],
                    "absolute_error": abs(p["robust_kl"] - event["observed"]),
                }
            )
    write(folder / f"b{batch}-predictions.csv", rows)
    lines.append(
        "<h3>交互預測消融</h3><p>各方法先預測相同組合，再取得 validation 實測。no_feedback 只加總單項影響，additive 同時學習實測交互修正。其餘方法加入不同交互先驗。誤差越低越好。</p>"
    )
    lines.append(
        table(
            ["度量", "平均絕對誤差", "組合數"],
            [
                [
                    m,
                    mean(r["absolute_error"] for r in rows if r["method"] == m),
                    len(history),
                ]
                for m in history[0]["predicted"]
            ],
        )
    )
    lines.append(
        "<details><summary>逐組預測</summary>"
        + table(rows[0].keys(), [r.values() for r in rows])
        + "</details>"
    )
    (folder / f"b{batch}.html").write_text("".join(lines))
    meta = json.loads((out / "protocol.json").read_text())
    head = """<!doctype html><html lang=zh-Hant><meta charset=utf-8><title>Unified Pareto</title><style>
    body{font:16px/1.6 system-ui;color:#17304a;margin:3% auto;max-width:1180px;padding:16px}
    div{overflow:auto}table{font-size:14px;border-collapse:collapse;width:100%}th,td{white-space:nowrap;text-align:right;padding:7px;border-bottom:1px solid #dde5eb}th,summary{cursor:pointer;background:#edf4f8;padding:10px}td:first-child,th:first-child{position:sticky;left:0;text-align:left;background:#edf4f8}svg{display:block;max-width:100%;margin:auto}h2{border-bottom:2px solid #00796c}</style><h1>Llama 3.2-3B · Unified Pareto</h1>"""
    head += f"<p>{escape(meta['mode'])} · 8,064 + 128 tokens · 峰值 ≤ {meta['budget']} MiB · TTFT ≤ {meta['ttft']} ms · 留一最壞 ΔPPL ≤ 0.5%、KL ≤ 0.002、檢索遺失 ≤ 5%。quick 只有 32 個位置和一題檢索，不宜定案。</p>"
    page = (
        head + "".join(f.read_text() for f in sorted(folder.glob("b*.html"))) + SCRIPT
    )
    (folder / "index.tmp").write_text(page)
    (folder / "index.tmp").replace(folder / "index.html")
