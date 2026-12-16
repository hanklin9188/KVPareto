"""Export only fitted codec and routing parameters needed at inference."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from nanovllm.recoverable.packing import MENU


def export(src, dest):
    plan = json.loads((src / "allocation.json").read_text())["plan"]
    geos = torch.load(src / "metric_geo.pt", map_location="cpu", weights_only=True)
    heads = torch.load(src / "fit.pt", map_location="cpu", weights_only=True)["heads"]
    state = {}
    epsilon = {}
    for i, (opt, g, h) in enumerate(zip(plan, geos, heads, strict=True)):
        _, r, budget = MENU[opt]
        if not r:
            continue
        state[f"{i}.encoder"] = g["encoder"][:, :, :r].contiguous()
        state[f"{i}.decoder"] = g["decoder"][:, :r].contiguous()
        epsilon[i] = h["eps"]
        if budget:
            for key in ["basis", "weight"]:
                state[f"{i}.{key}"] = h[key].contiguous()
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "allocation.json").write_text(
        json.dumps({"plan": plan, "epsilon": epsilon}, indent=2)
    )
    save_file(state, dest / "codec.safetensors")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
