"""Read-only analysis of completed checkpoints, including partial runs."""

import csv
from html import escape
from statistics import median

from evaluation.dashboard import SCRIPT, chart, table
from evaluation.data import OUT
from phase2.policies import LENGTHS, forecast
from phase2.worker import digest, read
from unified.compare import timing


def export(name, rows):
    if not rows:
        return "<p>尚無可用測量。</p>"
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / "review" / f"{name}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return table(cols, [[r.get(k) for k in cols] for r in rows])


def comparison(curves, observations, decision, passed, checks):
    results = []
    for l in map(str, LENGTHS):
        times = {n: median(row[l]) for n, row in observations.items() if n in curves}
        if not times:
            continue
        oracle = min(times.values())
        routes = {
            k: decision[k]["route"][l] for k in ("one", "nominal", "two", "prefix")
        }
        routes.update({k: decision[k] for k in ("short", "decode", "winner")})
        for method, n in routes.items():
            if n not in times:
                continue
            t = times[n]
            results.append(
                {
                    "length": int(l),
                    "policy": method,
                    "config": n,
                    "quality": passed.get(n),
                    "prefix_pass": checks.get(n, {}).get(l),
                    "seconds": t,
                    "regret_pct": 100 * (t / oracle - 1),
                    "predicted": forecast(curves[n], int(l)),
                    "tested": len(times),
                    "eligible": len(curves),
                }
            )
    return results


def plot(rows, b):
    if not rows:
        return ""
    poly = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 315" width="900">'
    ]
    high = max(1, max(r["regret_pct"] for r in rows)) * 1.08
    for i in range(5):
        y = 266 - 50 * i
        poly.append(
            f'<path d="M75 {y} H850" stroke="#dce4eb"/><text x="8" y="{y + 5}">{high * i / 4:.1f}%</text>'
        )
    for l in LENGTHS:
        poly.append(
            f'<text text-anchor="middle" x="{75 + 0.77 * (l - 32)}" y="296">{l}</text>'
        )
    for j, (m, color) in enumerate(
        zip(
            ["short", "decode", "winner", "one", "nominal", "two", "prefix"],
            [
                "#8e6b46",
                "#cb5943",
                "#4b61ab",
                "#92839d",
                "#5997b7",
                "#636e73",
                "#007669",
            ],
            strict=True,
        )
    ):
        pts = [
            (75 + 0.77 * (r["length"] - 32), 266 - 200 * r["regret_pct"] / high)
            for r in rows
            if r["policy"] == m
        ]
        if not pts:
            continue
        x = 46 + j * 121
        poly.append(
            f'<text x="{x}" y="27" fill="{color}" font-weight="bold">{m}</text>'
        )
        if len(pts) == len(LENGTHS):
            points = " ".join(f"{x},{y}" for x, y in pts)
            poly.append(
                f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="2.4"/>'
            )
        for x, y in pts:
            poly.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
    svg = "".join(poly) + "</svg>"
    (OUT / "review" / f"b{b}-regret.svg").write_text(svg)
    return svg


def publish():
    jobs = OUT / "jobs"
    header = read(OUT / "protocol.json")
    data = {}
    errors = []
    profile = []
    azure = []
    fixed = []
    q = []
    lengths = []
    decisions = []
    gaps = []
    prefix_rows = []
    analysis = []
    input_hashes = {}
    for file in sorted(jobs.glob("*.job")):
        task = read(file)
        b = task["batch"]
        n = task["name"]
        split = task["split"]
        kind = task["kind"]
        if task["interactive"]:
            n += "-interactive"
        if file.with_suffix(".error").exists():
            errors.append(dict(job=file.stem, **read(file.with_suffix(".error"))))
            continue
        path = file.with_suffix(".done")
        if not path.exists():
            continue
        r = read(path)
        data[b, n, split, kind] = r
        if kind == "profile":
            profile.append(
                dict(
                    batch=b,
                    engine=n,
                    **{
                        k: r.get(k)
                        for k in (
                            "kernel_ms",
                            "graph_launches",
                            "graph_time_ms",
                            "graph_median_ms",
                            "matched",
                        )
                    },
                )
            )
        if kind == "azure":
            for rate, runs in r.items():
                if rate in ("1", "4"):
                    azure.append(
                        dict(
                            engine=n,
                            rate=rate,
                            **{k: median(row[k] for row in runs) for k in runs[0]},
                        )
                    )
        if kind in ("fixed", "capacity"):
            if (split, b) not in input_hashes:
                input_hashes[split, b] = digest(
                    read(OUT / (split + ".ids"))[: 8064 * b]
                )
            assert r["inputs"] == input_hashes[split, b]
            try:
                t = timing(r, b, trials=1 if header["quick"] else 5)
            except ValueError:
                # Some engines never have a 64-step fully active window.
                from flagship_report import metrics

                trials = [metrics(run, b) for run in r["runs"]]
                t = {
                    k: median(row[k] for row in trials)
                    for k in (
                        "tps",
                        "ttft_ms",
                        "tpot_ms",
                        "completion95_ms",
                        "good_tps",
                    )
                }
                t.update(decode=None, max_gap_ms=max(row["worst_ms"] for row in trials))
            fixed.append(
                dict(
                    batch=b,
                    engine=n,
                    split=split,
                    **t,
                    device_peak_mib=max(v["peak_mib"] for v in r["runs"]),
                    torch_mib=r.get("peak_mib"),
                    **r["manifest"],
                )
            )
        if "quality" in r:
            for l, probe in r["quality"][-1].get("prefixes", {}).items():
                prefix_rows.append(
                    {
                        "batch": b,
                        "engine": n,
                        "split": split,
                        "length": l,
                        "kl": probe["robust_kl"],
                        "delta": probe["robust_pct"],
                    }
                )
            for probe, res in zip(("standard", "holdout"), r["quality"], strict=True):
                q.append(
                    dict(
                        batch=b,
                        engine=n,
                        split=split,
                        probe=probe,
                        **{
                            k: v
                            for k, v in res.items()
                            if k not in ("windows", "hits", "prefixes")
                        },
                    )
                )
        if kind == "length":
            for l, v in r["lengths"].items():
                lengths.append(
                    {
                        "batch": b,
                        "engine": n,
                        "length": int(l),
                        "seconds": median(v),
                        "tps": b * int(l) / median(v),
                    }
                )
    body = [
        """<!DOCTYPE html><html lang="zh-Hant"><meta charset="UTF-8"><meta name="viewport" content="width=device-width"><title>URTC · Phase 2</title>
 <style>body{font:16px/1.6 system-ui;color:#193247;max-width:1150px;margin:auto;padding:2vw}h2{border-top:2px solid teal;padding-top:1em}div{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:7px;border-bottom:1px solid #dae1ea}th,summary{cursor:pointer;color:#006a64}td:nth-child(2){text-align:left}svg{max-width:100%;height:auto}summary{padding:.6em}</style><h1>URTC · 輸出長度與精度決策</h1>"""
    ]
    body.append(
        f"<p>{escape(header['device'])} · {'流程檢查' if header['quick'] else '正式測量'} · 已存 {len(data)} 項，異常 {len(errors)} 項。點選表頭排序。</p>"
    )
    if not errors:
        (OUT / "review/errors.csv").unlink(missing_ok=True)
    if errors:
        body.append(
            "<details open><summary>未完成與 OOM</summary>"
            + export("errors", errors)
            + "</details>"
        )
    body.append(
        "<p>8,064 輸入與 128 輸出為主比較。各批次先鎖定驗證選型，再做 test。pass 同時檢查標準和額外長續文。TTFT 表格為請求平均，選型另限制整批最慢首 token。跨框架的品質只在 B1 比較，未驗證的檢索狀態留白。</p>"
    )
    for b in header["batches"]:
        p = OUT / f"frozen-{b}.json"
        if not p.exists():
            continue
        d = read(p)
        body.append(f"<h2>Batch {b}</h2>")
        passed = {}
        from phase2.policies import summarize

        for n, source in d["sources"].items():
            v = data[b, n, "validation", "fixed"]
            test = data.get((b, n, "test", "fixed"))
            row = summarize(v)
            if test:
                passed[n] = summarize(test)["pass"]
            decisions.append(
                {
                    "batch": b,
                    "engine": n,
                    "source": source,
                    "guard": row["guard"],
                    "winner": n == d["winner"],
                    "plain": n == d["plain"],
                    "fixed": n == d["fixed"],
                    "test_pass": passed.get(n),
                    "v_kl": row["robust_kl"],
                    "v_pct": row["robust_pct"],
                    "t_kl": summarize(test)["robust_kl"] if test else None,
                }
            )
        chosen = d["winner"]
        body.append(
            f"<p>保留品質裕度後選出 <b>{escape(chosen)}</b>，測試門檻 {passed.get(chosen, '待測')}。一般門檻選出 {escape(d['plain'])}，固定候選選出 {escape(d['fixed'])}。</p>"
        )
        subset = [
            r
            for r in fixed
            if r["split"] == "test"
            and r["batch"] == b
            and r["engine"]
            in {
                chosen,
                "bf16",
                "qc7",
                "qc7__mi",
                "af__mf",
                "qc7__split",
                "vllm",
                "vllm-kv",
                "vllm-w",
                "vllm-wkv",
                "trt",
                "sglang",
                "sglang-w",
            }
        ]
        body.append(
            chart("端到端吞吐 · tok/s", [(r["engine"], r["tps"]) for r in subset])
        )
        body.append(
            export(
                f"b{b}-main",
                [
                    dict(
                        engine=r["engine"],
                        quality=passed.get(r["engine"]),
                        **{
                            k: r[k]
                            for k in (
                                "tps",
                                "decode",
                                "ttft_ms",
                                "tpot_ms",
                                "completion95_ms",
                                "max_gap_ms",
                                "good_tps",
                                "device_peak_mib",
                            )
                        },
                    )
                    for r in subset
                ],
            )
        )
        curves = {
            n: data[b, n, "validation", "fixed"]["curve"]
            for n in d["sources"]
            if summarize(data[b, n, "validation", "fixed"])["guard"]
        }
        obs = {
            n: r["lengths"]
            for (batch, n, s, k), r in data.items()
            if batch == b and k == "length"
        }
        checks = {
            n: summarize(data[b, n, "test", "fixed"])["prefix_pass"] for n in passed
        }
        routes = comparison(curves, obs, d, passed, checks)
        body.append(
            "<h3>固定輸入 7,168 · 各輸出長度的相對耗時損失</h3><p>基準為驗證通過且已完成該長度量測的最快方案。越低越好。short 針對短輸出，decode 只看斜率，winner 固定使用主實驗選型。one 與 two 最多保留一或兩組配置，nominal 忽略計時波動。prefix 同時限制該長度及更短檢查點的失真。prefix_pass 使用兩段 1024-token 續文的前綴檢查。</p>"
        )
        for m in ("short", "decode", "winner", "one", "nominal", "two", "prefix"):
            chosen_rows = [x for x in routes if x["policy"] == m]
            if not chosen_rows:
                continue
            complete = len(chosen_rows) == len(LENGTHS) and all(
                x["tested"] == x["eligible"] for x in chosen_rows
            )
            analysis.append(
                {
                    "batch": b,
                    "policy": m,
                    "complete": complete,
                    "audited": sum(x["prefix_pass"] is not None for x in chosen_rows),
                    "prefix_failures": sum(
                        x["prefix_pass"] is False for x in chosen_rows
                    ),
                    "policies": len({x["config"] for x in chosen_rows}),
                    "predicted_bound_pct": 100 * d[m]["bound"]
                    if m in ("prefix", "one", "two", "nominal")
                    else None,
                    "measured_worst_pct": max(x["regret_pct"] for x in chosen_rows)
                    if complete
                    else None,
                    "prediction_mae_ms": 1000
                    * sum(abs(x["seconds"] - x["predicted"]) for x in chosen_rows)
                    / len(chosen_rows),
                }
            )
        body.extend(
            [
                plot(routes, b),
                export(f"b{b}-summary", [r for r in analysis if r["batch"] == b]),
                "<details><summary>逐長度選型與實測</summary>",
                export(f"b{b}-routes", routes),
                "</details>",
            ]
        )
        for pair, info in d["crossings"].items():
            a, z = pair.split(" vs ")
            if a not in obs or z not in obs:
                continue
            left = data[b, a, "test", "length"].get("completion_curve", [])
            right = data[b, z, "test", "length"].get("completion_curve", [])
            last = max(
                (
                    i
                    for i, (u, v) in enumerate(zip(left, right, strict=True), 1)
                    if v > u
                ),
                default=0,
            )
            actual = last + 1 if last < len(left) else None
            for l in LENGTHS:
                gap = median(obs[a][str(l)]) - median(obs[z][str(l)])
                gaps.append(
                    dict(
                        batch=b,
                        pair=pair,
                        **info,
                        length=l,
                        long_run_stable=actual,
                        actual_saving_s=gap,
                        stable_violation=info["stable"] is not None
                        and l >= info["stable"]
                        and gap < 0,
                    )
                )
    body.append(
        "<h2>完整對照與消融</h2><p>GPU 使用量取 NVML 20 ms 採樣峰值。torch_mib 只含原生 PyTorch 配置。Azure 重播、Nsight 和正式計時使用不同試次。時間表中的 low 和 high 為端到端吞吐的五次範圍。stable 是觀測區間內預測的持續領先起點，逐點檢查是否被推翻。</p>"
    )
    for filename, title, records in [
        (
            "capacity",
            "Batch 12 / 16 容量壓力測試（僅測速度）",
            [r for r in fixed if r["batch"] > 8],
        ),
        ("strategy", "跨批次策略比較", analysis),
        ("selection", "選型與門檻", decisions),
        ("performance", "全部效能", fixed),
        ("prefixes", "各長度前綴的穩健品質", prefix_rows),
        ("quality", "品質探針", q),
        ("lengths", "各長度獨立重播", lengths),
        ("crossings", "損益平衡檢驗", gaps),
        ("azure", "動態到達", azure),
        ("profiles", "Nsight Systems", profile),
    ]:
        body.append(
            f"<details><summary>{title}</summary>"
            + export(filename, records)
            + "</details>"
        )
    page = OUT / "review/index.html"
    page.with_suffix(".tmp").write_text("".join(body) + SCRIPT + "</html>")
    page.with_suffix(".tmp").replace(page)
