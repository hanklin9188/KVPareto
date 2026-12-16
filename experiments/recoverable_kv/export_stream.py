"""Export only fitted codec and routing parameters needed at inference."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from nanovllm.recoverable.packing import STREAM_MENU


def export(src, dest, allocation=None):
    spec = json.loads((allocation or src / "allocation.json").read_text())
    plan = spec["plan"]
    precision = {
        k: spec[k] for k in ("key_bits", "value_bits", "delay_pages") if k in spec
    }
    geos = torch.load(src / "metric_geo.pt", map_location="cpu", weights_only=True)
    heads = torch.load(src / "fit.pt", map_location="cpu", weights_only=True)["heads"]
    state = {}
    epsilon = {}
    for i, (opt, g, h) in enumerate(zip(plan, geos, heads, strict=True)):
        _, r, budget = STREAM_MENU[opt]
        if r in (0, 128):
            continue
        state[f"{i}.encoder"] = g["encoder"][:, :, :r].contiguous()
        state[f"{i}.decoder"] = g["decoder"][:, :r].contiguous()
        epsilon[i] = h["eps"]
        if budget:
            for key in ["basis", "weight"]:
                state[f"{i}.{key}"] = h[key].contiguous()
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "allocation.json").write_text(
        json.dumps({"plan": plan, "epsilon": epsilon, **precision}, indent=2)
    )
    save_file(state, dest / "codec.safetensors")


if __name__ == "__main__":
    export(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]) if len(sys.argv) > 3 else None,
    )
