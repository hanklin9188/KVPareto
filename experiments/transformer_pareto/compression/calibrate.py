import torch
from flagship import engine, replay

from evaluation.data import OUT, ids


def main():
    e = engine("dense", 1)
    records = {}
    for i, l in enumerate(e.e.model_runner.model.model.layers):

        def collect(m, args, i=i):
            z = args[0]
            if len(z) > 512:
                records[i] = (
                    z[::4].detach().cpu(),
                    m.weight.detach().float().norm(dim=0).cpu(),
                )

        l.mlp.down_proj.register_forward_pre_hook(collect)
    replay(e, [[0, 8064, 1]], ids("train", 8064))
    assert len(records) == 28
    torch.save(records, OUT / "activations.pt")


if __name__ == "__main__":
    main()
