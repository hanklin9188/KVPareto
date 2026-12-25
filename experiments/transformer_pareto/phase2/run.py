"""GPU trials are isolated. Only validation records can change the route."""

import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from evaluation.data import OUT
from phase2.policies import FIXED, families, key, select, summarize
from phase2.report import publish
from phase2.worker import read, save
from search.choose import solve
from unified.layouts import label, plan
from unified.optimizer import design, propose

KV = Path(__file__).resolve().parents[2] / "recoverable_kv"
JOBS = OUT / "jobs"
OFFICIAL = {
    "vllm": "VL",
    "vllm-kv": "VL",
    "vllm-w": "VL",
    "vllm-wkv": "VL",
    "sglang": "SG",
    "sglang-w": "SG",
    "trt": "TRT",
}
QUICK = os.getenv("P2_QUICK") == "1"
BUDGET = 16000
TTFT = 10000


def ensure(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(
                f"Protocol changed at {path}. Use PHASE2_RUN to start a separate run."
            )
    else:
        save(path, data)


def env_for(name):
    py = os.getenv(OFFICIAL[name], "") if name in OFFICIAL else sys.executable
    env = os.environ.copy()
    if name in OFFICIAL:
        base = Path(py).parent.parent
        lib = next(base.glob("lib/python*/site-packages/nvidia/cu13"), None)
        if lib:
            env.update(
                CUDA_HOME=str(lib),
                CUDA_PATH=str(lib),
                PATH=f"{base}/bin:{lib}/bin:" + env["PATH"],
                LD_LIBRARY_PATH=f"{base}/lib:{lib}/lib:"
                + env.get("LD_LIBRARY_PATH", ""),
            )
        if name == "trt":
            env["OPAL_PREFIX"] = str(base)
    return py, env


def job(kind, b, name, config=None, split="test", interactive=False):
    official = name in OFFICIAL
    task = {
        "name": name,
        "batch": b,
        "kind": kind,
        "plan": config,
        "split": split,
        "external": official,
        "quick": QUICK,
        "interactive": interactive,
    }
    tag = f"{split}-{b}-{kind}-" + ("interactive-" if interactive else "") + name
    jobfile = JOBS / (tag + ".job")
    ensure(jobfile, task)
    done = jobfile.with_suffix(".done")
    error = jobfile.with_suffix(".error")
    log = jobfile.with_suffix(".log")
    if done.exists():
        error.unlink(missing_ok=True)
        return read(done)
    if (
        error.exists()
        and read(error)["status"] == "OOM"
        and not os.getenv("P2_RETRY_OOM")
    ):
        return None
    py, env = env_for(name)
    print(time.strftime("%H:%M:%S"), tag, flush=True)
    cmd = [py, "-m", "phase2.worker", str(jobfile)]
    if kind == "profile":
        profile = jobfile.with_suffix("")
        cmd = (
            [
                "nsys",
                "profile",
                "--force-overwrite=true",
                "--sample=none",
                "--cpuctxsw=none",
                "--trace=cuda,nvtx",
                "--cuda-graph-trace=node",
                "--export=sqlite",
                "-o",
                str(profile),
            ]
            + (["--cuda-flush-interval=1000"] if name.startswith("sglang") else [])
            + cmd
        )
    try:
        with log.open("w") as file:
            with subprocess.Popen(
                cmd,
                env=env,
                stdout=file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            ) as proc:
                try:
                    code = proc.wait(timeout=1800)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                    raise
                if code:
                    raise subprocess.CalledProcessError(code, cmd)
            if kind == "profile":
                from flagship_trace import analyze

                db = profile.with_suffix(".sqlite")
                analyze(db)
                result = read(profile.with_suffix(".json"))
                timed = read(JOBS / f"test-{b}-fixed-{name}.done")
                result["matched"] = result["output_hash"] in {
                    r["hash"] for r in timed["runs"]
                }
                save(done, result)
                for ext in (".sqlite", ".nsys-rep"):
                    profile.with_suffix(ext).unlink(missing_ok=True)
        data = read(done)
        error.unlink(missing_ok=True)
        return data
    except (
        OSError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        sqlite3.Error,
        ValueError,
        AssertionError,
        RuntimeError,
    ) as exc:
        done.unlink(missing_ok=True)
        msg = log.read_text(errors="replace")[-5000:]
        oom = any(
            s in msg
            for s in (
                "CUDA out of memory",
                "MemoryError: Need",
                "torch.OutOfMemoryError",
                "CUDA_ERROR_OUT_OF_MEMORY",
            )
        )
        invalid = "FloatingPointError: non-finite" in msg
        status = "OOM" if oom else ("INVALID" if invalid else "ERROR")
        save(error, {"status": status, "reason": str(exc), "log": log.name})
        print(status, log, str(exc), msg[-300:], flush=True)
        if (
            official
            or kind in ("profile", "capacity")
            or ((oom or invalid) and name != "bf16")
        ):
            return None
        raise


def search(b, blocks):
    measured = {}
    excluded = set()
    sources = {}

    def run(keys, source):
        if keys in measured or keys in excluded:
            return
        name = label(keys)
        d = job("fixed", b, name, plan(keys, blocks), "validation")
        if d is None:
            excluded.add(keys)
            return
        r = summarize(d)
        measured[keys] = dict(r, curve=d["curve"])
        sources[name] = source

    run((), "control")
    for n in design(blocks)[0]:
        run((n,), "single")
    for n in FIXED:
        run(key(n), "fixed")
    use = [{k: v for k, v in block.items() if (k,) in measured} for block in blocks]
    keys = design(use)[0]
    data = {k: v for k, v in measured.items() if set(k) <= set(keys)}
    for turn in range(1 if QUICK else 3):
        # Two competing priors, matched observations. The second fits signed pairs.
        proposals = {}
        for kind, prior in [("sum", None), ("feedback", np.zeros((len(keys),) * 2))]:
            choice = propose(
                use,
                data,
                prior,
                BUDGET,
                TTFT,
                excluded=[k for k in excluded if set(k) <= set(keys)],
            )
            if choice:
                proposals.setdefault(choice, []).append(kind)
        if not proposals:
            break
        for choice, source in proposals.items():
            run(choice, f"{turn + 1} " + ",".join(source))
            if choice in measured:
                data[choice] = measured[choice]
    pool = {label(k): r for k, r in measured.items()}
    eligible = {n: r for n, r in pool.items() if r["guard"]}
    decision = dict(
        fixed=solve(
            {
                n: r
                for n, r in pool.items()
                if sources[n] in ("control", "fixed", "single")
            },
            BUDGET,
            TTFT,
        ),
        plain=solve(pool, BUDGET, TTFT),
        winner=solve(eligible, BUDGET, TTFT),
        sources=sources,
        **select(pool),
    )
    ensure(OUT / f"frozen-{b}.json", decision)
    return pool, decision


def study(b, blocks):
    pool, policy = search(b, blocks)

    def cfg(name):
        return plan(key(name), blocks)

    for i, name in enumerate(pool, 1):
        job("fixed", b, name, cfg(name))
        if i % 8 == 0:
            publish()
    publish()
    # Measure every eligible validation policy, even when it loses on test.
    for name, r in pool.items():
        if r["guard"] or name in ("bf16", "qc7", "qc7__mi"):
            job("length", b, name, cfg(name))
    chosen = policy["winner"]
    for name in dict.fromkeys(["bf16", "qc7", "qc7__mi", chosen]):
        if (JOBS / f"test-{b}-fixed-{name}.done").exists() and not QUICK:
            job("profile", b, name, cfg(name))
    if b == 4:
        for name in dict.fromkeys(["qc7", chosen]):
            job("azure", b, name, cfg(name))
            if cfg(name).get("kv"):
                job("azure", b, name, cfg(name), interactive=True)
                job("fixed", b, name, cfg(name), interactive=True)
    publish()


def prepare():
    from torch import cuda

    from evaluation.data import ids

    if cuda.get_device_capability() < (8, 9):
        raise RuntimeError("Native E4M3 requires SM89+ here")
    protocol = {
        "version": 1,
        "batches": [1] if QUICK else [1, 4, 8],
        "model": os.environ["LARGE"],
        "data": os.environ["DATA"],
        "device": cuda.get_device_name(),
        "quick": QUICK,
        "budget": BUDGET,
        "ttft": TTFT,
    }
    ensure(OUT / "protocol.json", protocol)
    for split in ("validation", "test"):
        data = ids(split, 81920 if QUICK or split == "validation" else 16 * 8064)
        ensure(OUT / (split + ".ids"), data)
        if split == "test":
            ensure(OUT / "llama.ids", data)


def main():
    if sys.argv[1:] == ["--report-only"]:
        publish()
        return
    if len(sys.argv) != 1:
        raise ValueError("Use bash phase2.sh [--report-only]")
    JOBS.mkdir(exist_ok=True)
    batches = [1] if QUICK else [1, 4, 8]
    # The parent must not hold a CUDA context during the benchmarks.
    subprocess.run(
        [sys.executable, "-c", "from phase2.run import prepare; prepare()"], check=True
    )
    ensure(OUT / "trace.json", read(KV / "results/scale/trace.json"))
    scores = job("calibrate", 1, "train", split="train")["scores"]
    blocks = families(scores)
    ensure(OUT / "families.json", blocks)
    publish()
    for b in batches:
        study(b, blocks)
    if not QUICK:
        route = read(OUT / "frozen-8.json")
        for b in [12, 16]:
            for name in dict.fromkeys(
                [
                    "bf16",
                    "qc7",
                    "qc7__mi",
                    route["winner"],
                    *route["prefix"]["route"].values(),
                ]
            ):
                job("capacity", b, name, plan(key(name), blocks))
        publish()
        for name in OFFICIAL:
            for b in batches:
                if not job("fixed", b, name):
                    continue
                if b == 1:
                    job("quality", b, name)
                if b == 4:
                    job("azure", b, name)
                job("profile", b, name)
            for b in [12, 16]:
                job("capacity", b, name)
            publish()
    publish()
    print("Review:", OUT / "review/index.html")
    if list(JOBS.glob("*.error")):
        print("Some measurements unavailable. See exceptions in report.")


if __name__ == "__main__":
    main()
