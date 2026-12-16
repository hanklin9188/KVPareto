"""Rebuild the three bundled projection matrices from the QC calibration run."""

import json
import sys
from pathlib import Path

import torch


def export(geometry, dest):
    state = torch.load(geometry, map_location="cpu", weights_only=True)
    expected = json.loads(
        (Path(__file__).parent / "results/selective/grid.json").read_text()
    )["fit_hash"]
    if state["hash"] != expected:
        raise ValueError("Unexpected fit set")
    x = (
        torch.stack([state["layers"][i]["query_hash"] for i in (0, 5, 27)])
        .bfloat16()
        .contiguous()
    )
    if x.shape != (3, 8, 128, 16) or not torch.isfinite(x).all():
        raise ValueError("Bad query sketch")
    dest.write_bytes(x.view(torch.uint8).numpy().tobytes())


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
