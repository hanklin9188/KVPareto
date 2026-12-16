"""Recompute native matched comparisons without GPU dependencies."""

import json
import sys
from math import isclose
from pathlib import Path
from statistics import median


def report(folder):
    def read(name):
        return json.loads((folder / f"{name}.json").read_text())

    for n in (8192, 16384):
        print(
            n,
            "mode | KV MiB | pack ms | prefill ms | decode | generate | delta % | PPL | KL | agreement %",
        )
        for mode in ("dense", "kl_mma", "stream16", "stream8", "stream4"):
            row = read(f"serving_{n}_4_{mode}")
            quality = read(f"native_{n}_{mode}")
            assert (
                row["mode"] == quality["mode"] == mode
                and row["length"] == quality["length"] == n
            )
            samples = row["samples"][1:]
            assert len(samples) == 3
            m = {k: median(x[k] for x in samples) for k in samples[0]}
            assert all(isclose(x["total_s"] * x["tps"], 512) for x in samples)
            if mode == "dense":
                ref = m["tps"]
                digest = quality["hash"]
            assert digest == quality["hash"]
            if "kv_bytes" in row:
                size = row["kv_bytes"]
            elif mode == "dense":
                size = 4 * n * 28 * 2 * 8 * 128 * 2
            else:
                # Same fixed BF16 plan. Older timing records predate the byte counter.
                size = json.loads(
                    (folder.parent / "kl" / f"quality_{n}.json").read_text()
                )["scores"]["kl_mma"]["kv"]
            print(
                f"{mode:9} {size / 2**20:.2f} {m['pack_ms']:.2f} {1000 * m['prefill_s']:.1f} {m['decode_tps']:.2f} {m['tps']:.2f} {100 * (m['tps'] / ref - 1):+.2f} {quality['ppl']:.4f} {quality['kl']:.6f} {100 * quality['agreement']:.2f}"
            )
    for bits in (16, 8, 4):
        d = read(f"continuous_{bits}")
        print(
            bits,
            "min top1",
            min(d["agreement"]),
            "matched prefill",
            min(d["same_prefill"]),
            "scheduler tokens/s",
            d["median_tps"],
        )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
