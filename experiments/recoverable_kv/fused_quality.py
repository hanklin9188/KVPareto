"""Compare fused packed pages against Compact on matched 8K test blocks."""

import copy
import math

import torch

from calibration import STEPS, N, digest, setup
from fused_calibrate import reconstruct
from fused_layout import MODES, ROOT, layout
from hash_study import compress, modes, write


@torch.inference_mode()
def main():
    args, model, read = setup()
    out = args.out
    state = torch.load(out / "geometry.pt", map_location="cuda", weights_only=True)
    gs = state["layers"]
    for i, g in enumerate(gs):
        g["seed"] = 812 + i
    baseline = dict(modes(ROOT / "hash"))
    plans = {k: baseline[k] for k in ("dense", "compact", "tight")}
    plans.update({k: layout(out, k) for k in MODES if k != "tight"})
    records = []
    for ids in read("test", 24 * (N + 1)).view(24, N + 1)[8:]:
        prefix = N - 256
        past = model.model(ids[None, :prefix], use_cache=True).past_key_values
        row = {}
        for mode, plan in plans.items():
            if mode in ("compact", "dense", "tight"):
                cache, _, _ = compress(past, gs, mode, plan)
            else:
                cache = copy.copy(past)
                cache.layers = [copy.copy(layer) for layer in past.layers]
                for layer, g, config in zip(cache.layers, gs, plan, strict=True):
                    # Zero padding fills the uncompressed last page only.
                    k, v = [
                        torch.nn.functional.pad(
                            x[0].transpose(0, 1), (0, 0, 0, 0, 0, 256)
                        )
                        for x in (layer.keys, layer.values)
                    ]
                    restored = reconstruct((k, v, None), g, config)
                    layer.keys, layer.values = [
                        x[:prefix].transpose(0, 1)[None] for x in restored
                    ]
            lp = (
                model(
                    ids[None, prefix:N],
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=STEPS,
                )
                .logits[0]
                .float()
                .log_softmax(-1)
            )
            if mode == "dense":
                ref = lp
            nll = -lp.gather(1, ids[N - STEPS + 1 :, None]).mean().item()
            row[mode] = {
                "ppl": math.exp(nll),
                "kl": (ref.exp() * (ref - lp)).sum(-1).mean().item(),
            }
            del cache
        records.append({"hash": digest(ids), "modes": row})
        write(out / "windows.json", records)
        print("evaluated", len(records), flush=True)


if __name__ == "__main__":
    main()
