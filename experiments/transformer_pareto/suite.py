"""Serial Llama study. Existing records stay in place. No GPU work on --report-only."""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from evaluation.dashboard import KV, OUT, REVIEW, ROOT, build


def job(cmd, folder=KV, **extra):
    env = {
        **os.environ,
        "OUT": str(OUT / "native"),
        "BATCHES": "1 4 8 12",
        "LLAMA_AUDIT": "0",
        **extra,
    }
    print(time.strftime("%F %T"), *cmd, flush=True)
    if cmd[:2] != ["bash", "pipeline.sh"]:
        subprocess.run(cmd, cwd=folder, env=env, check=True)
        return
    with subprocess.Popen(cmd, cwd=folder, env=env) as proc:
        while True:
            try:
                code = proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                try:
                    build("TransformerPareto B" + env["BATCHES"] + " 量測中")
                except (OSError, ValueError, KeyError) as err:
                    print("Snapshot deferred:", err)
                continue
            if code:
                raise subprocess.CalledProcessError(code, cmd)
            break


def check(path):
    if not path.is_file() or not path.stat().st_size:
        raise RuntimeError(f"Missing result {path}. Inspect logs in {path.parent}")


def native(official):
    base = OUT / "native"
    base.mkdir(exist_ok=True)
    arms = ["dense", "q_off", "qc7"]
    if official:
        for k in ("VL", "SG", "TRT"):
            if not Path(os.getenv(k, "")).is_file():
                raise RuntimeError(f"Set {k} to the engine Python executable")
        arms += ["vllm", "fp8", "trt", "sglang"]
    if not shutil.which("nsys"):
        raise RuntimeError("nsys required for fresh profiling")
    if not (base / "llama.ids").exists():
        job([sys.executable, "scale_trace.py", "--tokens-only"], TRACE_TOKENS="98304")
    for a in arms:
        for b in [1, 4, 8, 12]:
            tag = f"{a}_{b}"
            log = base / f"{tag}.log"
            ok = base / f"{tag}.ok"
            if not ok.exists() and not (base / f"{tag}.oom").exists():
                job(["bash", "flagship.sh", a], BATCHES=str(b))
                if not ok.exists():
                    msg = log.read_text(errors="replace")
                    if "MemoryError: Need " in msg or "CUDA out of memory" in msg:
                        (base / f"{tag}.oom").write_text("OOM")
                    else:
                        check(ok)
            if not ok.exists():
                continue
            cap = base / f"capture_{tag}"
            if not cap.with_suffix(".ok").exists():
                for suffix in [".sqlite", ".nsys-rep"]:
                    f = cap.with_suffix(suffix)
                    if f.exists():
                        f.rename(f.with_name(f.name + str(time.time_ns())))
                job(["bash", "flagship_aux.sh", "profile", a], BATCHES=str(b))
                check(cap.with_suffix(".ok"))
            job(["bash", "residency.sh", a], BATCHES=str(b))
            check(base / tag / "ok")
        job(["bash", "flagship_aux.sh", "quality", a])
        check(base / f"quality_{a}.json")
        build("原生固定批次量測中")
    azure = base / "azure"
    azure.mkdir(exist_ok=True)
    shutil.copyfile(KV / "results/scale/trace.json", azure / "trace.json")
    if not (azure / "llama.ids").exists():
        job(
            [sys.executable, "scale_trace.py", "--tokens-only"],
            OUT=str(azure),
            TRACE_TOKENS="40960",
        )
    tasks = {"layer": sys.executable, "qc7": sys.executable}
    if official:
        tasks.update(
            vllm=os.environ["VL"], trt=os.environ["TRT"], sglang=os.environ["SG"]
        )
    for a, py in tasks.items():
        flag = azure / (a + ".ok")
        if not flag.exists():
            job([py, "scale_run.py", "llama", a], OUT=str(azure))
            flag.write_text("ok")
    job([sys.executable, "scale_report.py", str(azure)])
    build("固定批次及 Azure 重播完成")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--official", action="store_true")
    p.add_argument("--skip-native", action="store_true")
    args = p.parse_args()
    if args.official and args.skip_native:
        p.error("--official cannot be combined with --skip-native")
    if args.report_only:
        build("已存資料快照")
        return
    for entry in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            parts = entry.read_bytes().split(bytes(1))
        except OSError:
            continue
        if any(
            v in parts[:4]
            for v in [
                b"pipeline.sh",
                b"evaluation/worker.py",
                b"study.py",
                b"flagship.py",
            ]
        ):
            raise RuntimeError(
                "Existing GPU benchmark detected. Wait for it to exit or use --report-only."
            )
    try:
        build("開始或續跑")
        if not args.skip_native:
            native(args.official)
        for batch in ("1", "4", "8"):
            build("TransformerPareto B" + batch + " 量測中")
            job(
                ["bash", "pipeline.sh", "full", "all"],
                ROOT / "experiments/transformer_pareto",
                OUT=str(OUT),
                BATCHES=batch,
            )
        build("本次排定流程已結束", require_complete=True)
    except BaseException:
        build("流程中斷，請查看 run.log")
        raise
    print("Open", REVIEW / "index.html")


if __name__ == "__main__":
    main()
