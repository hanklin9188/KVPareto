"""Matched fixed-budget comparison on identical WikiText test prompts."""

import json
import math

import torch
from cache import Geometry
from compare_metric import make_cache, measure
from depth import N, setup
from scale import BatchDecode, build


@torch.inference_mode()
def main():
    args, model, read = setup(long_context=True)
    plan = json.loads((args.out / "allocation.json").read_text())["plan"]
    skip, n = (167000, 2 * N) if args.long else (116000 + N + 1, N)
    ids = read("test", skip + 4 * (n + 1))[skip:].view(4, n + 1)
    dense, _ = build(model, ids, None, [0] * 28)
    engines = {"dense": BatchDecode(model, dense, [0] * 28, 4, n)}
    for key, folder in [("gradient", args.out.parent / "unified"), ("kl", args.out)]:
        heads = torch.load(folder / "fit.pt", weights_only=True)["heads"]
        geos = [
            Geometry(**g)
            for g in torch.load(folder / "metric_geo.pt", weights_only=True)
        ]
        packed, routes = make_cache(dense, geos, heads, plan)
        engines[key] = BatchDecode(model, packed, plan, 4, n, routes=routes)
        if key == "kl":
            engines["kl_mma"] = BatchDecode(
                model, packed, plan, 4, n, routes=routes, tensor_core=True
            )
    results = measure(engines, ids)
    results.update(context=n, gpu=torch.cuda.get_device_name(), plan=plan)
    for name, s in results["scores"].items():
        print(name, s["tps"], math.exp(s["nll"]), s.get("kl"), s["agreement"])
    (args.out / f"quality_{n}.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
