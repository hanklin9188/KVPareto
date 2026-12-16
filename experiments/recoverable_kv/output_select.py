import numpy as np


def catalogue(n):
    rows = [[-1] * n, [0] * n]
    for i in range(n):
        for a in (1, 2, 3):
            row = [0] * n
            row[i] = a
            rows.append(row)
    for i in range(n):
        for j in range(n):
            if i != j:
                row = [0] * n
                row[i], row[j] = 2, 3
                rows.append(row)
    return rows


def choose(loss, n):
    x = np.asarray(loss)
    rows = catalogue(n)
    if x.shape != (8, len(rows)) or not np.isfinite(x).all():
        raise ValueError("Invalid probes")
    # Penalize the worst of two independent four-prompt blocks.
    z = x.reshape(2, 4, -1).mean(1)
    if np.any(z[:, 1] <= 0):
        raise ValueError("Invalid reference KL")
    relative = z / z[:, 1:2]
    allowed = [
        i for i, row in enumerate(rows) if i > 1 and row.count(2) == row.count(3)
    ]

    def score(i):
        return relative[:, i].max(), relative[:, i].mean()

    return min(allowed, key=score)


def accept(rows):
    def safe(x):
        return x["worst_pct"] <= 0.5 and x["stress_kl"] <= 0.002

    a, b = rows["fixed"], rows["swap"]
    if safe(b) and b["tps"] >= a["tps"] and b["kl"] <= a["kl"] and b["ppl"] <= a["ppl"]:
        return "swap"
    return "fixed" if safe(a) else None
