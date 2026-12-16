"""Package only the selected Llama projections, in ascending layer order."""

import hashlib
import json
import sys
from pathlib import Path

import torch


def export(root, dest):
    decision = json.loads((root / "decision.json").read_text())
    if decision["winner"] not in decision["feasible"]:
        raise ValueError("Cannot export an infeasible layout")
    layers = {i: r for i, r in enumerate(decision["layout"]) if r[0] < 256}
    if not layers:
        raise ValueError("No aggregation selected. Keep the existing k8v8 policy.")
    g = torch.load(root / "sketches.pt", weights_only=True, map_location="cpu")
    t = torch.stack([g[i]["query_hash"] for i in layers])
    assert (
        t.dtype == torch.bfloat16
        and t.shape == (len(layers), 8, 128, 16)
        and t.isfinite().all()
    )
    raw = t.view(torch.uint8).numpy().tobytes()
    manifest = {"layers": layers, "sha256": hashlib.sha256(raw).hexdigest()}
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "llama_qc7.bf16").write_bytes(raw)
    (dest / "llama_qc7.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
