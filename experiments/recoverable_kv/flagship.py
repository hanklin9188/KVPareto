"""Single isolated cohort configuration. NVML samples the entire device."""

import ctypes as c
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

from scale_run import VLLM, Nano, replay

ROOT = Path(os.environ.get("OUT", "."))
NATIVE = ("dense", "k_off", "q_off", "exit", "qc7")
ARMS = NATIVE + ("vllm", "fp8", "trt", "sglang")


def engine(arm, b):
    path = os.environ["LARGE"]
    if arm in NATIVE:
        return Nano(path, arm, b, budget=1.0)
    if arm in ("vllm", "fp8"):
        return VLLM(path, b, arm == "fp8")
    from scale_async import Async

    return Async(arm, path, b)


class Monitor:
    def __init__(self):
        lib = c.CDLL("libnvidia-ml.so.1")
        device = c.c_void_p()
        mem = (c.c_ulonglong * 3)()
        if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(0, c.byref(device)):
            raise RuntimeError("NVML cannot access GPU 0")

        def sample():
            if lib.nvmlDeviceGetMemoryInfo(device, c.byref(mem)):
                raise RuntimeError("NVML memory query failed")
            return mem[2] / 2**20

        self.sample = sample
        self.stop = threading.Event()

    def start(self):
        self.values = [self.sample()]
        self.stop.clear()

        def monitor():
            while not self.stop.wait(0.02):
                self.values.append(self.sample())

        self.t = threading.Thread(target=monitor, daemon=True)
        self.t.start()

    def finish(self):
        self.stop.set()
        self.t.join()
        return max(self.values + [self.sample()])


def main(arm, b):
    ids = json.loads((ROOT / "llama.ids").read_text())[: 8064 * b]
    assert len(ids) == 8064 * b and arm in ARMS
    rows = [[0, 8064, 128]] * b
    out = ROOT / f"{arm}_{b}.json"
    data = {
        "arm": arm,
        "batch": b,
        "revision": Path(os.environ["LARGE"]).name,
        "inputs": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "runs": [],
        "warmup": [],
    }
    e = engine(arm, b)
    if arm == "sglang":
        data["pool_tokens"] = e.engine._scheduler_init_result.scheduler_infos[0][
            "max_total_num_tokens"
        ]
    elif arm == "trt":
        pool = e.engine.get_kv_cache_capacity()
        if pool.get("maxNumTokens"):
            data["pool_tokens"] = pool["maxNumTokens"]
    m = Monitor()
    for i in range(7):
        m.start()
        run = replay(e, rows, ids)
        run["peak_mib"] = m.finish()
        assert run["peak_mib"] > 5000 and all(len(r) == 128 for r in run["times"])
        if i < 2:
            data["warmup"].append(run["seconds"])
        else:
            data["runs"].append(run)
        print(arm, b, i, run["seconds"], run["peak_mib"], flush=True)
        out.write_text(json.dumps(data) + "\n")
    if hasattr(e, "close"):
        e.close()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
