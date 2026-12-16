"""Build the query hash projections used by the benchmark."""

import torch

from calibration import N, digest, setup, trace
from hash_groups import geometry


@torch.inference_mode()
def main():
    args, model, read = setup()
    ids = read("validation", N)
    traces, _ = trace(model, ids)
    gs = [geometry(k, q, 812 + i) for i, (k, v, q) in enumerate(traces)]
    torch.save(
        {
            "hash": digest(ids),
            "layers": [{name: g[name] for name in ("f", "query_hash")} for g in gs],
        },
        args.out / "geometry.pt",
    )


if __name__ == "__main__":
    main()
