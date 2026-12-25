import torch

from compression.layout import fit
from evaluation.data import OUT


def main():
    records = torch.load(OUT / "activations.pt", weights_only=True)
    bank = {}
    for i, (z, n) in records.items():
        z, n = z.cuda(), n.cuda()
        for count in [128, 256, 512, 1024]:
            for method in ["prune", "activation", "output"]:
                plan, risk = fit(z, n, count, method)
                bank[i, count, method] = ([x.cpu() for x in plan], risk)
    torch.save(bank, OUT / "bank.pt")


if __name__ == "__main__":
    main()
