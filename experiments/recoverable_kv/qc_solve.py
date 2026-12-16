"""Compile measured joint failures into maximal forbidden subcubes, then minimize GPU cost."""

import itertools
import json
import math
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from qc_design import ACTIONS, COUNT, design

K = len(ACTIONS)
LIMITS = np.array([math.log1p(0.005), 0.002, 0.05])
FULL = 3584 * 2**20


def metrics(data):
    windows = data["wiki"]
    questions = data["retrieval"]
    anchor = [q for q in questions if q["answers"]["0"] == q["gold"]]
    if not anchor:
        raise ValueError("No reference hits")

    def avg(name, key):
        return mean(w["scores"][name][key] for w in windows)

    base = min(avg("0", "nll"), avg("bf16", "nll"))
    result = {}
    for name in windows[0]["scores"]:
        if name == "bf16":
            continue
        nll = avg(name, "nll")
        losses = sum(q["answers"][name] != q["gold"] for q in anchor)
        result[name] = {
            "ppl": math.exp(nll),
            "delta_nll": nll - base,
            "kl": avg(name, "kl"),
            "risk": losses / len(anchor),
            "losses": losses,
            "eligible": len(anchor),
            "hits": sum(q["answers"][name] == q["gold"] for q in questions),
        }
    return result


def vector(m):
    return np.array([m["delta_nll"], m["kl"], m["risk"]])


def interaction_coefficients(values):
    coeff = values.copy()
    for j in range(K):
        for i in range(COUNT):
            if i & (1 << j):
                coeff[i] -= coeff[i ^ (1 << j)]
    return coeff


def approximation(values, order):
    coeff = interaction_coefficients(values)
    result = np.zeros_like(values)
    for i in range(COUNT):
        for j in range(COUNT):
            if i & j == j and j.bit_count() <= order:
                result[i] += coeff[j]
    return result


def forbidden(bad):
    # A face fixes bits in mask to assignment. Keep only faces with no larger bad parent.
    faces = set()
    for pattern in itertools.product((-1, 0, 1), repeat=K):
        mask = sum(1 << i for i, x in enumerate(pattern) if x != -1)
        val = sum(1 << i for i, x in enumerate(pattern) if x == 1)
        if all(bad[j] for j in range(COUNT) if j & mask == val):
            faces.add((mask, val))
    return sorted(
        (mask, val)
        for mask, val in faces
        if not any(
            mask & (1 << i) and (mask & ~(1 << i), val & ~(1 << i)) in faces
            for i in range(K)
        )
    )


def minimum_cover(bad, faces):
    """Minimize the number of face exclusions, without changing the feasible set."""
    rejected = np.flatnonzero(bad)
    if not len(rejected):
        return []
    cover = np.array(
        [[int(int(i) & mask == val) for mask, val in faces] for i in rejected]
    )
    res = milp(
        np.ones(len(faces)),
        integrality=np.ones(len(faces)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(cover, 1, np.inf),
        options={"mip_rel_gap": 0},
    )
    if not res.success:
        raise ValueError(res.message)
    selected = [faces[i] for i in np.flatnonzero(res.x > 0.5)]
    if any(bool(bad[i]) != any(i & m == v for m, v in selected) for i in range(COUNT)):
        raise RuntimeError("Invalid face certificate")
    return selected


def optimize(table, values, tight, capacity):
    bad = (values > LIMITS).any(axis=1)
    return solve_allowed(table, bad, bool(np.all(tight <= LIMITS)), capacity)


def solve_allowed(table, bad, allow_tight, capacity):
    """Exclude only certified failures. Unknown points remain eligible."""
    cuts = forbidden(bad)

    def linear(key):
        z = table["0"][key]
        return z, np.array(
            [table[str(1 << j)][key] - z for j in range(K)] + [table["tight"][key] - z]
        )

    b, mem = linear("bytes")
    _, time = linear("us")
    constraints = [LinearConstraint(mem / FULL, -np.inf, capacity - b / FULL)]
    # t=1 represents the standalone Tight control, and disables all interventions.
    constraints.append(LinearConstraint([1] * K + [K], 0, K))
    for mask, val in minimum_cover(bad, cuts):
        a = [
            0 if not mask & (1 << i) else (-1 if val & (1 << i) else 1)
            for i in range(K)
        ]
        constraints.append(LinearConstraint(a + [1], 1 - val.bit_count(), np.inf))
    res = milp(
        time / 1e3,
        integrality=np.ones(K + 1),
        bounds=Bounds(0, [1] * K + [int(allow_tight)]),
        constraints=constraints,
        options={"mip_rel_gap": 0},
    )
    feasible = [
        str(i)
        for i in range(COUNT)
        if not bad[i] and table[str(i)]["bytes"] <= capacity * FULL
    ]
    if allow_tight and table["tight"]["bytes"] <= capacity * FULL:
        feasible.append("tight")
    if not feasible:
        if res.status != 2:
            raise RuntimeError(res.message)
        return None, [], cuts
    if not res.success:
        raise ValueError(res.message)
    name = (
        "tight"
        if res.x[-1] > 0.5
        else str(sum(1 << j for j in range(K) if res.x[j] > 0.5))
    )
    assert name in feasible and math.isclose(
        table[name]["us"], min(table[i]["us"] for i in feasible)
    )
    return name, feasible, cuts


def decide(data):
    assert len(data["wiki"]) == 6 and [x["index"] for x in data["retrieval"]] == list(
        range(24, 40)
    )
    table = design()
    m = metrics(data)
    values = np.stack([vector(m[str(i)]) for i in range(COUNT)])
    tight = vector(m["tight"])
    winner, valid, cuts = optimize(table, values, tight, 0.60)
    if winner is None:
        raise ValueError("No feasible measured layout")
    info = {}
    for order in (1, 2):
        estimated = approximation(values, order)
        pred, ok, _ = optimize(table, estimated, tight, 0.60)
        info[str(order)] = {
            "winner": pred,
            "false_accepts": sorted(set(ok) - set(valid)),
            "false_rejects": sorted(set(valid) - set(ok)),
            "mae": np.abs(estimated - values).mean(axis=0).tolist(),
        }
    scenarios = [
        metrics({**data, "wiki": data["wiki"][:j] + data["wiki"][j + 1 :]})
        for j in range(6)
    ]
    worst = {
        key: np.max([vector(d[key]) for d in [m, *scenarios]], axis=0) for key in m
    }
    robust, stable, rcuts = optimize(
        table, np.stack([worst[str(i)] for i in range(COUNT)]), worst["tight"], 0.60
    )
    if robust is None:
        raise ValueError("No stable layout")
    return {
        "robust": robust,
        "robust_plan": table[robust],
        "stable": stable,
        "robust_faces": [list(pair) for pair in rcuts],
        "worst": {k: v.tolist() for k, v in worst.items()},
        "winner": winner,
        "additive": info["1"]["winner"],
        "calibration": m,
        "feasible": valid,
        "forbidden_faces": [list(pair) for pair in cuts],
        "ablation": info,
        "tight_budget_winner": optimize(table, values, tight, 0.35)[0],
        "selected": table[winner],
        "baseline": table["0"],
        "tight": table["tight"],
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    decision = decide(json.loads((root / "cal.json").read_text()))
    (root / "decision.json").write_text(
        json.dumps(decision, indent=2, allow_nan=False) + "\n"
    )
    print(decision["winner"], decision["ablation"], len(decision["feasible"]))
