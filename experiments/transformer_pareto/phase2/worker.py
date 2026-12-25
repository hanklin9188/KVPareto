"""One isolated engine per task. The parent owns search, routing and checkpoints."""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from flagship import Monitor
from scale_report import trial
from scale_run import replay

ROOT = Path(os.environ["OUT"])


def digest(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(p, x):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, allow_nan=False))
    t.replace(p)


def external(arm, b, audit=False):
    path = os.environ["LARGE"]
    if arm.startswith("vllm"):
        from scale_run import VLLM

        return VLLM(
            path,
            b,
            arm in ("vllm-kv", "vllm-wkv"),
            audit,
            weight_fp8=arm in ("vllm-w", "vllm-wkv"),
        )
    from scale_async import Async

    return Async(
        "sglang" if arm == "sglang-w" else arm,
        path,
        b,
        audit=audit,
        weight_fp8=arm == "sglang-w",
    )


def quality(e, job, data):
    import torch
    from flagship_processors import VOCAB

    base = job["name"] == "bf16"
    official = job.get("external")
    if not official:
        from evaluation.worker import needle, teacher
        from search.choose import stats
    folder = ROOT / ("teacher-" + job["split"] + "-" + str(job["batch"]))
    folder.mkdir(exist_ok=True)

    def logits(prompt, gold):
        if not official:
            return teacher(e, prompt, gold)
        path = Path(os.environ["FLAG_TEACHER"])
        sc = path / "scores.bin"
        sc.unlink(missing_ok=True)
        np.asarray(gold, dtype=np.int32).tofile(path / "targets.bin")
        out = replay(e, [[0, len(prompt), len(gold)]], prompt)
        assert out["hash"] == digest([gold])
        scores = torch.from_numpy(
            np.fromfile(sc, dtype=np.float32).reshape(len(gold), VOCAB)
        )
        sc.unlink()
        return scores.log_softmax(-1)

    records = []
    n = 1 if job["quick"] else 8
    for series, count, start, prompt, length in [
        ("standard", n, 0, 8064, 32 if job["quick"] else 128),
        (
            "holdout",
            1 if job["quick"] else 2,
            65536,
            7168,
            32 if job["quick"] else 1024,
        ),
    ]:
        windows = []
        prefixes = {}
        hits = []
        for i in range(count):
            at = start + 8192 * i
            d = data[at : at + 8192]
            gold = d[prompt : prompt + length]
            y = logits(d[:prompt], gold)
            if not all(torch.isfinite(chunk).all().item() for chunk in y.split(64)):
                raise FloatingPointError("non-finite teacher log probabilities")
            target = folder / f"{series}{i}.pt"
            if base:
                tmp = target.with_suffix(".tmp")
                torch.save((digest(d), y), tmp)
                tmp.replace(target)
            sig, x = torch.load(target, weights_only=True)
            assert sig == digest(d)
            kl_tokens = torch.cat(
                [
                    (a.exp() * (a - b)).sum(-1)
                    for a, b in zip(x.split(32), y.split(32), strict=True)
                ]
            )
            nll = -y[range(length), gold]
            agree = (x.argmax(1) == y.argmax(1)).float()
            windows.append([float(t.mean()) for t in (nll, kl_tokens, agree)])
            if series == "holdout":
                for h in (32, 128, 256, 512, 1024):
                    if h <= length:
                        prefixes.setdefault(str(h), []).append(
                            [float(t[:h].mean()) for t in (nll, kl_tokens, agree)]
                        )
            del x, y
            if not official:
                hits.append(needle(e, d, i))
        loss, kl, agreement = np.mean(windows, axis=0)
        records.append(
            {
                "ppl": math.exp(loss),
                "kl": kl,
                "agreement": agreement,
                "hits": hits,
                "windows": windows,
            }
        )
        if not official:
            ref = (
                records[-1]
                if base
                else read(folder / "reference.json")[len(records) - 1]
            )
            records[-1].update(stats(records[-1], ref))
            if prefixes:
                records[-1]["prefixes"] = {}
                for h, w in prefixes.items():
                    cur = {
                        "windows": w,
                        "hits": hits,
                        "ppl": math.exp(float(np.mean(w, axis=0)[0])),
                    }
                    other = cur if base else ref["prefixes"][h]
                    cur.update(stats(cur, other))
                    records[-1]["prefixes"][h] = cur
    if base:
        save(folder / "reference.json", records)
    return records


def fixed(e, b, data, p, l, warm, reps):
    rows = [[0, p, l]] * b
    for _ in range(warm):
        replay(e, rows, data)
    res = []
    m = Monitor()
    for _ in range(reps):
        m.start()
        try:
            r = replay(e, rows, data)
        finally:
            peak = m.finish()
        if not all(len(x) == l for x in r["times"]):
            raise RuntimeError("Short output")
        r["peak_mib"] = peak
        res.append(r)
    return res


def task(job, path):
    import torch

    torch.manual_seed(17)
    torch.set_num_threads(4)
    if job["kind"] == "calibrate":
        from phase2.native import calibrate

        return {"scores": calibrate()}
    name = job["name"]
    b = job["batch"]
    kind = job["kind"]
    data = read(ROOT / (job["split"] + ".ids"))
    official = job.get("external")
    audit = kind == "quality"
    if official:
        if audit:
            folder = ROOT / ("audit-" + name)
            folder.mkdir(exist_ok=True)
            (folder / "targets.bin").unlink(missing_ok=True)
            os.environ.update(
                FLAG_ENGINE=name.split("-")[0],
                FLAG_TEACHER=str(folder),
            )
        e = external(name, b, audit)
        manifest = {}
    else:
        from residency import native_bytes

        from phase2.native import open_engine

        e, arm, manifest = open_engine(job["plan"], b, job.get("interactive", False))
        manifest["kv_mib"] = sum(native_bytes(e, arm)) / 2**20
    out = {"inputs": digest(data[: 8064 * b]), "manifest": manifest}
    warm, reps = (1, 1) if job["quick"] else (2, 5)
    if kind == "profile":
        import flagship_trace as tr
        from flagship_trace import capture

        tr.engine = lambda *args: e
        capture_name = arm if not official else name.split("-")[0]
        capture(capture_name, b)
        file = ROOT / f"capture_{capture_name}_{b}.json"
        file.replace(path.with_suffix(".json"))
        return out
    if audit:
        replay(e, [[0, 8064, 3]], data)
        out["quality"] = quality(e, job, data)
    elif kind == "azure":
        trace = read(ROOT / "trace.json")
        replay(e, [[0, n, 3] for _, n, _ in trace], data)
        for rate in (1, 4):
            rows = [[t / rate, n, l] for t, n, l in trace]
            out[str(rate)] = []
            for _ in range(1 if job["quick"] else 3):
                r = replay(e, rows, data)
                m = trial(r, rows)
                m["slo_pct"] = 100 * m["good"] / len(rows)
                m["good_rps"] = m["good"] / r["seconds"]
                out[str(rate)].append(m)
    elif kind == "length":
        out["lengths"] = {}
        from phase2.policies import LENGTHS

        for l in LENGTHS:
            runs = fixed(e, b, data, 7168, l, warm, reps)
            out["lengths"][str(l)] = [r["seconds"] for r in runs]
            if l == max(LENGTHS):
                out["completion_curve"] = np.median(
                    [np.max(r["times"], axis=0) for r in runs], axis=0
                ).tolist()
    else:
        if not official:
            torch.cuda.reset_peak_memory_stats()
        runs = fixed(e, b, data, 8064, 128, warm, reps)
        out["runs"] = runs
        if not official:
            out["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
            if kind != "capacity":
                out["quality"] = quality(e, job, data)
            if job["split"] == "validation":
                from phase2.policies import fit

                # Fit at the exact same context as the held-out length sweep.
                out["curve"] = fit(
                    fixed(e, b, data, 7168, 128, 1, 1 if job["quick"] else 3)
                )
    if hasattr(e, "close"):
        e.close()
    return out


if __name__ == "__main__":
    path = Path(sys.argv[1])
    job = read(path)
    result = task(job, path)
    if job["kind"] != "profile":
        save(path.with_suffix(".done"), result)
