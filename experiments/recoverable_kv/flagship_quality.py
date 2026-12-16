"""Serial teacher-forcing avoids scheduler reorder. No measurement from this run enters latency tables."""

import hashlib
import json
import math
import os
import sys

import numpy as np

from flagship import NATIVE, ROOT, VLLM, Nano, replay


def measure(arm):
    import torch

    torch.set_num_threads(4)
    from flagship_processors import VOCAB

    folder = ROOT / ("teacher_" + arm)
    targets = np.fromfile(folder / "targets.bin", dtype=np.int32)
    gold = torch.from_numpy(targets).long()
    assert len(gold) == 512

    def read(name):
        x = np.memmap(ROOT / f"teacher_{name}/scores.bin", dtype=np.float32, mode="c")
        return torch.from_numpy(x).reshape(512, VOCAB)

    ref, raw = read("dense"), read(arm)
    rows = []
    for i in range(0, 512, 16):
        a, b = [x[i : i + 16].double().log_softmax(-1) for x in (ref, raw)]
        kl = (a.exp() * (a - b)).sum(-1)
        nll = -b.gather(1, gold[i : i + 16, None]).flatten()
        top = a.argmax(-1) == b.argmax(-1)
        rows.extend(zip(nll.tolist(), kl.tolist(), top.tolist(), strict=True))
    nll, kl, top = np.mean(rows, axis=0)
    d = {
        "arm": arm,
        "positions": len(rows),
        "target_hash": hashlib.sha256(targets.tobytes()).hexdigest(),
        "ppl": math.exp(nll),
        "kl": kl,
        "top1": top,
        "per_token": rows,
    }
    print(arm, d["ppl"], kl, top, flush=True)
    (ROOT / f"quality_{arm}.json").write_text(json.dumps(d, allow_nan=False) + "\n")


def main(arm):
    folder = (ROOT / f"teacher_{arm}").resolve()
    folder.mkdir(exist_ok=True)
    os.environ.update(FLAG_ENGINE=arm, FLAG_TEACHER=str(folder))
    scores = folder / "scores.bin"
    targets = folder / "targets.bin"
    targets.unlink(missing_ok=True)
    scores.unlink(missing_ok=True)
    from flagship_processors import teacher

    path = os.environ["LARGE"]
    ids = json.loads((ROOT / "llama.ids").read_text())
    if arm in NATIVE:
        e = Nano(path, arm, 1)
        e.e.model_runner.sampler = lambda logits, temps: teacher(logits.clone()).argmax(
            -1
        )
    elif arm in ("vllm", "fp8"):
        e = VLLM(path, 1, arm == "fp8", audit=True)
    else:
        from scale_async import Async

        e = Async(arm, path, 1, audit=True)
    rows = [[0, 8064, 128]]
    replay(e, rows, ids)
    gold = [ids[i * 8064 : i * 8064 + 128] for i in range(1, 5)]
    np.asarray(gold, dtype=np.int32).tofile(targets)
    for i, t in enumerate(gold):
        out = replay(e, rows, ids[i * 8064 :])
        assert out["hash"] == hashlib.sha256(json.dumps([t]).encode()).hexdigest(), i
    if hasattr(e, "close"):
        e.close()
    measure(arm)


if __name__ == "__main__":
    main(sys.argv[1])
