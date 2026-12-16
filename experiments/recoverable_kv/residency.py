"""Separate memory pass. Measure engine workers, never the API proxy's allocator."""

import itertools
import json
import os
import sys
import threading
import time
from pathlib import Path

from flagship import NATIVE, ROOT, Monitor, engine, replay


def stats(reset=False):
    import torch

    if reset:
        torch.cuda.reset_peak_memory_stats(0)
    return [torch.cuda.max_memory_allocated(0), torch.cuda.max_memory_reserved(0)]


def native_bytes(e, arm):
    runner = e.e.model_runner
    if arm == "dense":
        return [runner.kv_cache.nbytes]
    windows = [m.window for m in runner.model.modules() if hasattr(m, "k_cache")]
    assert len(windows) == 28
    return [w.reader.cache.memory()["persistent_cache_bytes"] for w in windows]


def worker_stats(folder, reset=False):
    request = folder / "command"
    answer = folder / "reply"
    key = str(time.monotonic_ns())
    request.write_text(key + (" reset" if reset else " get"))
    for _ in range(300):
        if answer.exists():
            r = json.loads(answer.read_text())
            if r["key"] == key:
                return r["peak"]
        time.sleep(0.01)
    raise RuntimeError(f"no allocator response at {folder}")


def main(arm, b):
    folder = Path(os.environ["RESIDENCY_DIR"])
    ids = json.loads((ROOT / "llama.ids").read_text())[: 8064 * b]
    assert len(ids) == 8064 * b
    rows = [[0, 8064, 128]] * b
    e = engine(arm, b)
    if arm in NATIVE:
        kv = {"source": "native cache tensors", "storage_bytes": native_bytes(e, arm)}
        get = stats
    else:
        kv = None

        def get(reset=False):
            return worker_stats(folder, reset)

    print(kv, flush=True)
    for _ in range(2):
        replay(e, rows, ids)
    if arm not in NATIVE:
        kv = json.loads((folder / "kv.json").read_text())
    monitor = Monitor()
    data = {"arm": arm, "batch": b, "kv": kv, "runs": []}
    for i in range(5):
        baseline = get(True)
        samples = []
        stop = threading.Event()

        def poll(stop=stop, samples=samples):
            while not stop.is_set():
                samples.append((time.monotonic_ns(), monitor.sample()))
                stop.wait(0.001)

        t = threading.Thread(target=poll, daemon=True)
        t.start()
        run = replay(e, rows, ids)
        stop.set()
        t.join()
        peak = get()
        if arm not in NATIVE:
            run["blocks"] = json.loads((folder / "reply").read_text())["blocks"]
        assert len(samples) > 100
        run.update(
            peak_mib=max(x[1] for x in samples),
            samples=len(samples),
            sample_mean_ms=(samples[-1][0] - samples[0][0]) / 1e6 / (len(samples) - 1),
            max_poll_ms=max(y[0] - x[0] for x, y in itertools.pairwise(samples)) / 1e6,
            initial_bytes=baseline,
            peak_bytes=peak,
        )
        print(arm, b, i, peak, run["peak_mib"], flush=True)
        data["runs"].append(run)
        (folder / "data.json").write_text(json.dumps(data) + "\n")
    if hasattr(e, "close"):
        e.close()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
