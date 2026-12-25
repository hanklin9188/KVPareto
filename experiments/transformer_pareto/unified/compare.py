"""Audit a completed Llama URTC run against archived fixed-cohort timelines."""

import csv
import hashlib
import json
from html import escape
from pathlib import Path
from statistics import mean, median

from flagship_report import LABELS, ROOT, metrics
from residency_report import window

from evaluation.data import OUT, ids
from search.choose import solve, stats

BATCHES = (1, 4, 8)
REVIEW = OUT / "review"


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def write(name, records):
    with (REVIEW / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def digest(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


def timing(d, b, trials=5):
    runs = d["runs"]
    assert len(runs) == trials
    data = [metrics(dict(r, peak_mib=0), b) for r in runs]
    windows = [window(r) for r in runs]
    fields = [
        "tps",
        "ttft_ms",
        "ttft95_ms",
        "tpot_ms",
        "completion95_ms",
        "good_tps",
        "slo_pct",
    ]
    return {k: median(x[k] for x in data) for k in fields} | {
        "low": min(x["tps"] for x in data),
        "high": max(x["tps"] for x in data),
        "max_gap_ms": max(x["worst_ms"] for x in data),
        "decode": median(x["tps"] for x in windows)
        if all(x["active"] == b for x in windows)
        else None,
    }


def collect():
    cfg = read(OUT / "protocol.json")
    assert cfg["mode"] == "full"
    archive = {
        (x["engine"], int(x["batch"])): x
        for x in rows(ROOT.parent / "residency/summary.csv")
    }
    test = ids("test", 65536)
    frames = []
    ablations = []
    predictions = []
    for b in BATCHES:
        sig = digest(test[: 8064 * b])
        for a, n in LABELS.items():
            d = read(ROOT / f"{a}_{b}.json")
            assert d["inputs"] == sig and d["revision"] == Path(cfg["model"]).name
            mem = archive[n, b]
            t = timing(d, b)
            if t["decode"] is not None:
                assert abs(float(mem["pure_tps"]) - t["decode"]) < 1e-6
            frames.append(
                dict(
                    batch=b,
                    run="archive",
                    engine=n,
                    config=a,
                    passed="",
                    **t,
                    kv_mib=float(mem["kv_active_mib"]),
                    torch_mib=float(mem["allocated_peak_mib"]),
                )
            )
        decision = read(OUT / f"frozen-b{b}.json")
        winner = decision["winner"]
        pred = rows(REVIEW / f"b{b}-predictions.csv")
        for m in sorted({x["method"] for x in pred}):
            errs = [float(x["absolute_error"]) for x in pred if x["method"] == m]
            predictions.append(
                {"batch": b, "method": m, "count": len(errs), "mae": mean(errs)}
            )
        sets = {}
        for split in ("validation", "test"):
            folder = OUT / f"{split}-b{b}-full"
            ref = read(folder / "bf16.json")
            if split == "test":
                assert ref["signature"] == digest([test, cfg["model"]])
            records = {}
            for name in decision["candidates"]:
                d = read(folder / (name + ".json"))
                assert (
                    d["signature"] == ref["signature"]
                    and d["name"] == name
                    and d["split"] == split
                    and d["batch"] == b
                )
                d.update(stats(d, ref))
                t = timing(d, b)
                assert (
                    abs(d["tps"] - t["tps"]) < 1e-6
                    and abs(d["decode"] - t["decode"]) < 1e-6
                )
                passed = solve({name: d}, cfg["budget"], cfg["ttft"]) is not None
                records[name] = d
                common = dict(
                    batch=b,
                    run=split,
                    engine="URTC" if name == winner else name,
                    config=name,
                    passed=passed,
                    **t,
                    kv_mib=d["kv_mib"],
                    torch_mib=d["peak_mib"],
                )
                ablations.append(
                    dict(
                        **common,
                        selected=name == winner,
                        slowest_ttft_ms=d["ttft_ms"],
                        **{
                            k: d[k]
                            for k in (
                                "ppl",
                                "delta_pct",
                                "kl",
                                "agreement",
                                "robust_pct",
                                "robust_kl",
                                "lost",
                            )
                        },
                    )
                )
                if split == "test" and name in (winner, "bf16", "qc7", "qc7__mlp8"):
                    frames.append(common)
            sets[split] = records
        assert solve(sets["validation"], cfg["budget"], cfg["ttft"]) == winner
    write("frameworks.csv", frames)
    write("ablations.csv", ablations)
    write("prediction-mae.csv", predictions)
    return frames, ablations, predictions


def figure(frames):
    labels = [
        "URTC",
        "qc7",
        "bf16",
        "vLLM FP8 KV",
        "vLLM BF16",
        "TensorRT-LLM",
        "SGLang",
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="660" viewBox="0 0 1080 660"><rect width="100%" height="100%" fill="#fff"/><g font-family="Arial, sans-serif" fill="#193247">'
    ]

    def text(x, y, s, size=15, bold=400, color="#193247"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{color}">{escape(s)}</text>'
        )

    text(28, 40, "Llama 3.2-3B   /   Fixed-batch inference", 25, 700)
    text(
        28,
        68,
        "RTX 4080 SUPER     •     8,064 input + 128 output tokens     •     Five trials, median     •     Throughput in tokens/s",
        16,
    )
    for group, (field, title, limits) in enumerate(
        [
            ("tps", "End-to-end throughput", [80, 130, 155]),
            ("decode", "Decode · 64 steps", [150, 320, 550]),
        ]
    ):
        y = 109 + group * 254
        text(28, y, title, 17, 700)
        for j, b in enumerate(BATCHES):
            x = 265 + j * 264
            text(x, y, "Batch " + str(b), 16, 600)
            for i, n in enumerate(labels):
                r = next(r for r in frames if r["batch"] == b and r["engine"] == n)
                val = r[field]
                h = y + 30 + i * 28
                color = (
                    ("#b4531e" if not r["passed"] else "#00786e")
                    if i == 0
                    else ("#416b98" if i < 3 else "#859aa9")
                )
                if j == 0:
                    text(
                        28,
                        h,
                        {
                            "qc7": "QC7 Offline",
                            "bf16": "BF16 CUDA Graph",
                            "URTC": "URTC frozen",
                        }.get(n, n),
                        15,
                        600 if i == 0 else 400,
                    )
                if val is not None:
                    w = 160 * val / limits[j]
                    parts.append(
                        f'<rect x="{x}" y="{h - 12}" width="{w:.2f}" height="13" rx="2" fill="{color}"/>'
                    )
                    text(
                        x + w + 7,
                        h,
                        f"{val:.2f}" + ("*" if i == 0 and not r["passed"] else ""),
                        14,
                        600,
                    )
                else:
                    text(x, h, "No full-batch window", 14)
    text(
        28,
        594,
        "* Batch 1 failed the robust KL limit. Batches 4 and 8 passed. Bar scales vary by column.",
        15,
        600,
        "#a34a20",
    )
    text(
        28,
        622,
        "First three rows measured together. External engines are earlier runs with matching prompt IDs and different precision policies.",
        14,
    )
    return "".join(parts) + "</g></svg>"


def report(frames, ablations, predictions):
    svg = figure(frames)
    (REVIEW / "throughput.svg").write_text(svg)

    def table(data, fields):
        def fmt(x):
            if x is None:
                return "—"
            if isinstance(x, float):
                return f"{x:.6f}" if abs(x) < 0.01 else f"{x:.3f}"
            return escape(str(x))

        return (
            "<div><table><thead><tr>"
            + "".join(f"<th>{escape(k)}</th>" for k in fields)
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>" + "".join(f"<td>{fmt(r[k])}</td>" for k in fields) + "</tr>"
                for r in data
            )
            + "</tbody></table></div>"
        )

    page = [
        """<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>URTC · 開源框架與消融</title>
 <style>body{font:16px/1.65 system-ui;margin:auto;padding:2vw;max-width:1160px;color:#193247}svg{width:100%;height:auto}h2{margin:32px 0 8px;border-top:2px solid teal;padding-top:12px}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;width:100%}th,td{white-space:nowrap;text-align:right;padding:8px;border-bottom:1px solid #dfe7ec}td:first-child,th:first-child{position:sticky;left:0;text-align:left;background:#f1f7f9}th{cursor:pointer;background:#e2eeef}div{overflow-x:auto}summary{cursor:pointer;color:teal;font-weight:600;margin:12px 0}strong{color:#a34a20} @media print{div{overflow:visible}table{font-size:8px}td,th{padding:2px}}</style>
 <h1>URTC 與開源框架比較</h1><p>主表使用驗證集事先鎖定的 URTC 配置。橘色代表測試未過門檻。每欄使用自己的比例尺。點選表頭可排序。</p>""",
        svg,
        "<h2>驗證集選型與獨立測試</h2><p>通過條件包含留一法最差 ΔPPL ≤ 0.5%、KL ≤ 0.002、BF16 命中遺失 ≤ 5%、最慢首 token ≤ 10 秒、PyTorch 峰值 ≤ 16,000 MiB。品質採八段各 128 個位置及八題合成檢索，外部框架的舊品質樣本不同。</p>",
        table(
            [r for r in ablations if r["selected"]],
            [
                "config",
                "batch",
                "run",
                "passed",
                "ppl",
                "delta_pct",
                "kl",
                "robust_kl",
                "robust_pct",
                "agreement",
                "lost",
            ],
        ),
    ]
    for b in BATCHES:
        group = [r for r in frames if r["batch"] == b]
        test = [r for r in ablations if r["batch"] == b and r["run"] == "test"]
        feasible = [r for r in test if r["passed"]]
        best = max(feasible, key=lambda r: r["tps"]) if feasible else None
        page.append(f"<h2>Batch {b} · {len(feasible)} / {len(test)} 通過</h2>")
        if best:
            page.append(
                f"<p>事後觀察通過者中最快的是 {escape(best['config'])}，達 {best['tps']:.2f} tok/s。未回填至正式選型。</p>"
            )
        page.extend(
            [
                table(
                    group,
                    [
                        "engine",
                        "run",
                        "tps",
                        "low",
                        "high",
                        "decode",
                        "ttft_ms",
                        "tpot_ms",
                        "completion95_ms",
                        "max_gap_ms",
                        "kv_mib",
                    ],
                ),
                "<details><summary>服務指標與記憶體</summary>",
                table(
                    group,
                    [
                        "engine",
                        "run",
                        "ttft95_ms",
                        "good_tps",
                        "slo_pct",
                        "torch_mib",
                        "kv_mib",
                    ],
                ),
                "</details><details><summary>全部 Test 消融</summary>",
                table(
                    test,
                    [
                        "config",
                        "passed",
                        "tps",
                        "decode",
                        "ttft_ms",
                        "torch_mib",
                        "kv_mib",
                        "ppl",
                        "delta_pct",
                        "robust_pct",
                        "kl",
                        "robust_kl",
                        "agreement",
                        "lost",
                    ],
                ),
                "</details>",
            ]
        )
    page.extend(
        [
            "<h2>交互預測誤差</h2><p>各方法共用同一池候選，在取得每個組合的驗證結果前預測 robust KL。平均絕對誤差 MAE 越小越好。</p>",
            table(predictions, ["method", "batch", "count", "mae"]),
            """<h2>量測口徑</h2><p>archive 使用 GitHub 歷史資料，test 為本輪。模型版本及輸入 token 雜湊相同，權重精度、框架和執行時間不同。低高值是五次 E2E 的範圍。Decode 在全批活躍時測 64 步。首 token 與 TPOT 先取請求平均，再取五次中位數。max_gap_ms 為五次最長間隔。SLO 要求首 token ≤ 1.5 秒且最大間隔 ≤ 100 ms。Goodput 只計達標請求。</p><p>torch_mib 是 PyTorch allocated 峰值，不含框架外配置，且部分框架會預留較大的池。kv_mib 為該批指派的 KV 容量。跨框架比較時請勿將兩者視為整機實際顯存。</p>
 <script>for(const th of document.querySelectorAll('th'))th.onclick=()=>{let t=th.closest('table').tBodies[0],i=th.cellIndex,d=th.asc?-1:1;th.asc=!th.asc;let val=r=>r.cells[i].textContent; t.append(...Array.from(t.rows).sort((a,b)=>d*(isFinite(val(a))&&isFinite(val(b))?+val(a)-val(b):val(a).localeCompare(val(b)))))}</script></html>""",
        ]
    )
    (REVIEW / "comparison.html").write_text("".join(page))


if __name__ == "__main__":
    report(*collect())
