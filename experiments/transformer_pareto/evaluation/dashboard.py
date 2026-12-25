"""Offline, dependency-free HTML output from native and archived measurements."""

import base64
import csv
import hashlib
import json
import os
import shutil
from datetime import datetime
from html import escape
from pathlib import Path

from flagship_report import LABELS, summarize
from residency_report import audit

from search.menu import menu

ROOT = Path(__file__).resolve().parents[3]
KV = ROOT / "experiments/recoverable_kv"
TP = ROOT / "experiments/transformer_pareto"
OUT = Path(os.environ["OUT"]).resolve()
REVIEW = OUT / "review"
ARMS = ["dense", "q_off", "qc7", "vllm", "fp8", "trt", "sglang"]
HEADER = """<!doctype html><html lang="zh-Hant"><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>KVPareto · Llama 3.2-3B</title>
<style>
body{max-width:1180px;margin:0 auto;padding:24px;font:16px/1.65 system-ui;color:#172f47;background:#f6f9fc}
nav{position:sticky;top:0;background:#13324c;padding:10px;z-index:2}a{color:#00736a}nav a{color:white;margin:0 12px;text-decoration:none}
h1{letter-spacing:-1px}h2{margin-top:38px;border-bottom:2px solid #0a8276;scroll-margin:90px}
section,details{background:white;padding:16px;border-radius:10px;margin:14px 0}
summary,th{cursor:pointer;font-weight:650}div{overflow:auto}
table{border-collapse:collapse;min-width:100%;font-size:14px}td,th{text-align:right;padding:7px 10px;white-space:nowrap;border-bottom:1px solid #dee7ee}th{background:#e8eff5}td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:#edf3f7}
tr:hover{background:#eef9f6}strong{color:#00736a}img,svg{max-width:100%;display:block;margin:auto}small{color:#49637a}
@media print{nav{display:none}details{break-inside:avoid}body{background:white}}
</style>
<nav><a href="#now">進度</a><a href="#fixed">固定批次</a><a href="#search">搜尋</a><a href="#azure">Azure</a><a href="#prior">歷史對照</a></nav>
<h1>KVPareto ・ Llama 3.2-3B</h1>"""
SCRIPT = """<script>document.querySelectorAll('th').forEach(h=>h.onclick=()=>{
const t=h.closest('table').tBodies[0],i=h.cellIndex,d=h.dataset.dir==='1'?-1:1;h.dataset.dir=d;
[...t.rows].sort((a,b)=>{const x=a.cells[i].textContent,y=b.cells[i].textContent;
return d*(isNaN(+x)||isNaN(+y)?x.localeCompare(y):+x- +y)}).forEach(r=>t.appendChild(r))
})</script></html>"""


def read(p):
    return json.loads(p.read_text())


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.6f}" if abs(v) < 1 else f"{v:.3f}"
    return escape(str(v))


def table(cols, rows):
    body = "".join(
        "<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in r) + "</tr>" for r in rows
    )
    return (
        "<div><table><thead><tr>"
        + "".join(f"<th>{escape(v)}</th>" for v in cols)
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


def chart(title, pairs):
    if not pairs:
        return ""
    maximum = max(v for _, v in pairs) or 1
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 {58 + 32 * len(pairs)}" width="880"><text x="12" y="26" font-size="18" font-weight="bold">{escape(title)}</text>'
    ]
    for j, (key, v) in enumerate(pairs):
        y = 44 + j * 32
        w = v / maximum * 510
        color = "#087b71" if "qc7" in key.lower() else "#456798"
        lines.append(
            f'<text x="12" y="{y + 15}" font-size="14">{escape(key)}</text><rect x="246" y="{y}" width="{w}" height="18" rx="3" fill="{color}"/><text x="{255 + w}" y="{y + 15}">{v:.2f}</text>'
        )
    return "".join(lines) + "</svg>"


def img(p):
    return (
        '<img alt="'
        + p.stem
        + '" src="data:image/svg+xml;base64,'
        + base64.b64encode(p.read_bytes()).decode()
        + '">'
    )


def csvrows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def dump(name, rows):
    if not rows:
        return
    with (REVIEW / name).open("w") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def native_rows(base):
    rows = []
    if not (base / "llama.ids").exists():
        return rows
    ids = read(base / "llama.ids")
    for a in ARMS:
        quality = base / f"quality_{a}.json"
        q = read(quality) if quality.exists() else {}
        for b in (1, 4, 8, 12):
            tag = f"{a}_{b}"
            r = {"engine": LABELS[a], "batch": b}
            if (base / f"{tag}.oom").exists():
                rows.append(dict(r, status="OOM"))
                continue
            if not (base / f"{tag}.ok").exists():
                continue
            d = read(base / f"{tag}.json")
            sig = hashlib.sha256(json.dumps(ids[: 8064 * b]).encode()).hexdigest()
            if sig != d["inputs"] or d["revision"] != Path(os.environ["LARGE"]).name:
                raise ValueError(tag)
            r.update(summarize(d))
            if (base / tag / "ok").exists():
                z = read(base / tag / "data.json")
                z["inputs"] = sig
                r.update(audit(z, d, base))
            if (base / f"capture_{tag}.ok").exists():
                cap = read(base / f"capture_{tag}.json")
                r.update(
                    {
                        k: cap[k]
                        for k in [
                            "graph_median_ms",
                            "graph_launches",
                            "kernel_ms",
                            "graph_time_ms",
                        ]
                    }
                )
                r["profile_match"] = cap["output_hash"] in {
                    t["hash"] for t in d["runs"]
                }
            r.update({k: q.get(k) for k in ("ppl", "kl", "top1")})
            rows.append(r)
    return rows


def fixed(rows):
    if not rows:
        return "<p>尚無本次固定批次資料。</p>"
    text = "<small>8,064 輸入、128 輸出。速率為 tok/s，時間為 ms，容量為 MiB。Decode 僅計滿並行的 64 步。PPL、KL 及 Top-1 來自獨立的 512 個位置。Device 是 NVML 取樣峰值。</small>"
    keys = [
        "tps",
        "pure_tps",
        "ttft95_ms",
        "tpot_ms",
        "completion95_ms",
        "max_gap_ms",
        "good_tps",
        "slo_pct",
        "device_peak_mib",
        "kv_pool_mib",
        "kv_active_mib",
        "graph_median_ms",
        "kernel_ms",
        "ppl",
        "kl",
        "top1",
    ]
    for b in (1, 4, 8, 12):
        batch = [r for r in rows if r["batch"] == b]
        if not batch:
            continue
        text += f"<h3>Batch {b}</h3>" + chart(
            "端到端吞吐 · tok/s",
            [(r["engine"], r["tps"]) for r in batch if r.get("tps")],
        )
        text += table(
            [
                "引擎",
                "E2E",
                "Decode",
                "TTFT-P95",
                "TPOT",
                "完成P95",
                "最長間隔",
                "Goodput",
                "SLO%",
                "Device",
                "KV池",
                "KV已分配",
                "Replay",
                "核心總計",
                "PPL",
                "KL",
                "Top1",
            ],
            [
                [r["engine"]]
                + [r.get(k, "OOM" if r.get("status") == "OOM" else None) for k in keys]
                for r in batch
            ],
        )
    return text


def trials(folder):
    raw = csvrows(folder / "summary.csv")
    keys = [
        "name",
        "passes",
        "tps",
        "decode",
        "ttft_ms",
        "peak_mib",
        "model_mib",
        "kv_mib",
        "delta_pct",
        "kl",
        "robust_pct",
        "robust_kl",
        "agreement",
        "hits",
        "interaction_kl",
    ]
    top = sorted(
        [(r["name"], float(r["tps"])) for r in raw if r["passes"] == "True"],
        key=lambda x: -x[1],
    )[:10]
    data = (
        chart("符合門檻的配置 · 端到端 tok/s（最多十組）", top)
        or "<p>所有配置均未通過</p>"
    )
    data += table(
        [
            "配置",
            "通過",
            "E2E",
            "Decode",
            "TTFT",
            "峰值",
            "模型",
            "KV",
            "ΔPPL%",
            "KL",
            "最壞ΔPPL%",
            "最壞KL",
            "Top1",
            "命中",
            "KL交互",
        ],
        [[r[k] for k in keys] for r in raw],
    )
    contrasts = csvrows(folder / "contrasts.csv")
    if contrasts:
        data += (
            "<details><summary>配對消融</summary>"
            + table(contrasts[0].keys(), [r.values() for r in contrasts])
            + "</details>"
        )
    return data


def azure(d):
    s = ""
    for key, title in [("azure", "Azure 1×"), ("burst", "Azure 4×")]:
        rows = []
        for a, r in d.items():
            if key not in r or a in ["exit", "packed"]:
                continue
            v = r[key]
            rows.append(
                [
                    LABELS.get(a, "BF16 + T×L"),
                    v["tps"],
                    v["ttft95_ms"],
                    v["completion95_ms"],
                    v["worst_ms"],
                    v["good"],
                ]
            )
        s += chart(title + " · tok/s", [tuple(r[:2]) for r in rows]) + table(
            ["引擎", "tok/s", "TTFT P95 ms", "完成 P95 ms", "最長間隔 ms", "達標 /16"],
            rows,
        )
    return s


def build(status, require_complete=False):
    REVIEW.mkdir(exist_ok=True, parents=True)
    base = OUT / "native"
    fixed_data = native_rows(base)
    dump("native.csv", fixed_data)
    stages = []
    details = []
    combined = []
    selected = []
    for b in (1, 4, 8):
        tag = f"b{b}-full"
        sel = OUT / f"selection-{tag}.json"
        winner = read(sel)["winner"] if sel.exists() else None
        counts = []
        passed = "待測"
        for split in ("validation", "test"):
            folder = OUT / f"{split}-{tag}"
            counts.append(sum((folder / f"{k}.json").exists() for k in menu()))
            if not (folder / "summary.csv").exists():
                if counts[-1]:
                    active = [
                        read(folder / f"{k}.json")
                        for k in menu()
                        if (folder / f"{k}.json").exists()
                    ]
                    details.append(
                        f"<details open><summary>Batch {b} · {split} · 進行中，未選型</summary>"
                        + table(
                            ["配置", "E2E", "Decode", "TTFT", "Peak MiB", "PPL", "KL"],
                            [
                                [
                                    d[k]
                                    for k in (
                                        "name",
                                        "tps",
                                        "decode",
                                        "ttft_ms",
                                        "peak_mib",
                                        "ppl",
                                        "kl",
                                    )
                                ]
                                for d in active
                            ],
                        )
                        + "</details>"
                    )
                continue
            data = csvrows(folder / "summary.csv")
            if split == "test":
                ref = next(r for r in data if r["name"] == "bf16")
                for r in data:
                    if r["name"] in ("bf16", "qc7", winner):
                        selected.append(
                            [
                                b,
                                r["name"],
                                float(r["tps"]),
                                float(r["decode"]),
                                100 * (float(r["tps"]) / float(ref["tps"]) - 1),
                                float(r["peak_mib"]),
                                float(r["ttft_ms"]),
                                float(r["delta_pct"]),
                                float(r["kl"]),
                                r["passes"],
                            ]
                        )
                passed = next(
                    (r["passes"] for r in data if r["name"] == winner), "無決策"
                )
            combined.extend(dict(batch=b, split=split, **r) for r in data)
            details.append(
                f"<details><summary>Batch {b} · {split} · {len(data)} 組</summary>"
                + trials(folder)
                + "</details>"
            )
        stages.append([b, *counts, winner, passed])
    dump("transformer.csv", combined)
    done = sum(v + t for _, v, t, _, _ in stages)
    if require_complete and (done != 384 or len(combined) != 384):
        raise RuntimeError("Incomplete TransformerPareto run")
    page = [
        HEADER,
        f"<p>{datetime.now().astimezone():%F %T} · {escape(status)} · {escape(OUT.name)}</p>",
        '<h2 id="now">本次進度</h2>',
        f"<strong>TransformerPareto {done} / 384</strong> · 每批 64 組驗證及 64 組測試。點欄名可排序，橫向捲動查看完整指標。",
        table(["Batch", "驗證", "測試", "驗證選出", "測試通過"], stages),
        (
            table(
                [
                    "B",
                    "基準與入選方案",
                    "E2E",
                    "Decode",
                    "E2E vs BF16 %",
                    "Peak MiB",
                    "TTFT ms",
                    "ΔPPL%",
                    "KL",
                    "通過",
                ],
                selected,
            )
            if selected
            else "<p>尚未完成測試集，請勿以驗證集代替測試結果。</p>"
        ),
        '<h2 id="fixed">本次 KVPareto</h2>',
        fixed(fixed_data),
        '<h2 id="search">本次 TransformerPareto</h2><p>僅驗證集選型。測試集排序供診斷。峰值為 PyTorch allocated，TTFT 為每輪最晚首 token 的中位數。限制為最壞 ΔPPL ≤ 0.5%、KL ≤ 0.002、合成檢索遺失 ≤ 5%。</p>',
        *details,
        '<h2 id="azure">本次 Azure 動態負載</h2>',
    ]
    path = base / "azure/summary.json"
    page.append(azure(read(path)["llama"]) if path.exists() else "尚無本次重播。")
    page += [
        '<h2 id="prior">歷史對照 · 不計入本次排名</h2>',
        "<p>既有 RTX 4080 SUPER 實測。下方官方框架、校準與消融資料來自存檔，各組測量協定不同。</p>",
    ]
    archive = REVIEW / "archive"
    archive.mkdir(exist_ok=True)
    for name in [
        "flagship",
        "residency",
        "scale",
        "llama_profile",
        "llama_qc",
        "output",
        "layer",
    ]:
        obj = read(KV / f"results/{name}/summary.json")
        if name in ("layer", "output"):
            obj = obj["large"]
        (archive / f"{name}.json").write_text(json.dumps(obj, indent=2))
    for name in ("flagship", "residency"):
        shutil.copyfile(KV / f"results/{name}/summary.csv", archive / f"{name}.csv")
    prior = read(archive / "flagship.json")
    resident = read(archive / "residency.json")
    saved = [
        prior[a][b]
        | resident[a][b]
        | {"engine": LABELS[a], "batch": int(b)}
        | prior[a]["quality"]
        for a in ARMS
        for b in ("1", "4", "8", "12")
    ]
    page.append(
        "<details><summary>歷史固定批次 · 七組完整數值</summary>"
        + fixed(saved)
        + "</details>"
    )
    replay = read(archive / "scale.json")["llama"]
    replay["qc7"] = read(archive / "llama_qc.json")["native"]["qc7"]
    page.append(
        "<details><summary>歷史 Azure 重播 · QC7 為獨立測量</summary>"
        + azure(replay)
        + "</details>"
    )
    layer = read(archive / "layer.json")
    effect = read(archive / "output.json")["test"]
    page.append(
        "<details><summary>早期逐層量化與輸出敏感度</summary>"
        + table(
            ["配置", "tok/s", "PPL"],
            [
                ["BF16", layer["dense_tps"], layer["dense_ppl"]],
                ["mix12", layer["test"]["mix12"]["tps"], layer["test"]["mix12"]["ppl"]],
            ],
        )
        + "相對固定 K8/V4 的交換實驗變化（%）"
        + table(effect.keys(), [effect.values()])
        + "</details>"
    )
    figures = ROOT / "assets/research"
    page.append(img(figures / "curves/overview.svg"))
    for title, key in [
        ("固定批次、QC7 與官方框架", "throughput"),
        ("延遲", "latency"),
        ("顯存", "memory"),
        ("KV 與分配", "kv"),
        ("服務能力", "goodput"),
        ("品質", "quality"),
        ("GPU 時間", "gpu"),
        ("Graph Replay", "replay"),
        ("Azure 動態負載", "azure-rate"),
    ]:
        page.append(
            f"<details><summary>{title}</summary>"
            + img(figures / f"curves/{key}.svg")
            + "</details>"
        )
    for k in ("llama-qc7", "llama-profile"):
        page.append(img(figures / f"live-{k}.svg"))
    for name in ("core", "geometry", "confirm", "factorial"):
        d = TP / "results" / name
        page.append(
            f"<details><summary>{name} · 歷史測試集 · "
            + ("32" if name in ("core", "geometry") else "1,024")
            + " 個位置</summary>"
            + trials(d / "test")
            + "</details>"
        )
    for split in ("validation", "test"):
        for batch in (1, 4, 8):
            folder = OUT / f"{split}-b{batch}-full"
            for target in (
                folder / "contrasts.csv",
                OUT / f"selection-b{batch}-full.json",
            ):
                if target.exists():
                    name = (
                        f"{folder.name}-contrasts.csv"
                        if target.suffix == ".csv"
                        else target.name
                    )
                    shutil.copyfile(target, REVIEW / name)
    if path.exists():
        shutil.copyfile(path, REVIEW / "azure.json")
    page.append(SCRIPT)
    tmp = REVIEW / "index.tmp"
    tmp.write_text("".join(page))
    tmp.replace(REVIEW / "index.html")
