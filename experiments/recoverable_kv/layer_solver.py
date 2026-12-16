"""Robust multiple-choice MILP and native validation loop."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from portable_search import LIMITS, bounds, quality, read, save

OPTIONS = ((8, 4), (4, 8), (4, 4), (8, 8))


def solve(errors, budget, excluded=()):
    errors = np.asarray(errors, float)
    layers, m, s = errors.shape
    if m != len(OPTIONS) or not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("Invalid attention probes")
    n = layers * m
    # Minimize the maximum sum of local distortions across probe requests.
    risk = errors.reshape(n, s).T * 1e4
    rows = [
        LinearConstraint(
            np.c_[np.kron(np.eye(layers), np.ones((1, m))), np.zeros(layers)], 1, 1
        ),
        LinearConstraint(
            np.r_[np.tile(np.sum(OPTIONS, 1), layers), 0], 0, layers * budget
        ),
        LinearConstraint(np.c_[risk, -np.ones(s)], -np.inf, 0),
    ]
    for old in excluded:
        if len(old) != layers:
            raise ValueError("Invalid cut")
        mask = np.eye(m)[old].ravel()
        rows.append(LinearConstraint(np.r_[mask, 0], 0, layers - 1))
    res = milp(
        np.r_[np.zeros(n), 1],
        integrality=np.r_[np.ones(n), 0],
        bounds=Bounds(0, np.r_[np.ones(n), np.inf]),
        constraints=rows,
        options={"mip_rel_gap": 1e-5},
    )
    if res.status == 2:
        return None
    if not res.success:
        raise ValueError(res.message)
    return res.x[:-1].reshape(layers, m).argmax(1).tolist()


def plan(root, name, choice):
    path = root / name
    path.mkdir(exist_ok=True)
    save(
        path / "allocation.json",
        {
            "plan": [7] * len(choice),
            "key_bits": [OPTIONS[i][0] for i in choice],
            "value_bits": [OPTIONS[i][1] for i in choice],
            "delay_pages": [0] * len(choice),
        },
    )


def capture(engine, root, name):
    import torch
    from nanovllm.recoverable.serving import allocate

    r = engine.model_runner
    torch.cuda.synchronize()
    del r.graphs, r.graph_pool, r.graph_vars
    for module in list(r.model.modules()):
        if hasattr(module, "window"):
            module.window = None
    r.config.metric_cache = str(root / name)
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(r.config.hf_config.dtype)
    try:
        with torch.device("cuda"):
            allocate(r)
            r.capture_cudagraph()
    finally:
        torch.set_default_dtype(dtype)


def run(engine, root):
    from layer_native import B, N, timed
    from layer_native import quality as replay

    errors = np.array(read(root / "sensitivity.json"))
    h = engine.model_runner.config.hf_config
    dense = 4 * B * N * h.num_key_value_heads * h.head_dim * len(errors)

    def evaluate(name, split):
        timing = timed(engine, split)
        replay(engine, root, name, split)
        q = quality(root / split, name, 2, N)
        size = sum(
            m.window.reader.cache.memory()["persistent_cache_bytes"]
            for m in engine.model_runner.model.modules()
            if hasattr(m, "window")
        )
        row = {
            **timing,
            **q,
            "bytes": size,
            "pass": bool(
                np.all(bounds(q, "stress") <= LIMITS) and size <= dense * 0.60
            ),
        }
        print(
            split,
            name,
            timing["tps"],
            q["worst_pct"],
            q["stress_kl"],
            row["pass"],
            flush=True,
        )
        return row

    seen = [[0] * len(errors)]
    grid = {"base": evaluate("base", "validation")}
    for budget in (12, 14, 15):
        if budget > 12 and grid["mix12"]["pass"]:
            break
        if budget == 15 and grid["mix14"]["pass"]:
            break
        name = f"mix{budget}"
        choice = solve(errors, budget, seen)
        if choice is None:
            break
        seen.append(choice)
        plan(root, name, choice)
        capture(engine, root, name)
        grid[name] = evaluate(name, "validation")
    winner = select_measured(grid, dense)
    save(
        root / "locked.json",
        {"validation": grid, "winner": winner, "dense_bytes": dense},
    )
    tests = {}
    for name in dict.fromkeys(["base", "mix12", winner]):
        if name and name in grid:
            capture(engine, root, name)
            tests[name] = evaluate(name, "test")
    save(root / "result.json", tests)


def select_measured(grid, dense_bytes):
    """Maximize native TPS over profiled plans under explicit quality constraints."""
    if not grid:
        return None
    values = list(grid.values())
    costs = np.array(
        [
            [v["bytes"] / (0.6 * dense_bytes), *(bounds(v, "stress") / LIMITS)]
            for v in values
        ]
    )
    speed = np.array([v["tps"] for v in values])
    if not np.isfinite(costs).all() or not np.isfinite(speed).all():
        raise ValueError("Invalid native replay measurement")
    n = len(grid)
    result = milp(
        -speed,
        integrality=np.ones(n),
        bounds=Bounds(0, np.all(costs <= 1, axis=1).astype(float)),
        constraints=[
            LinearConstraint(np.ones(n), 1, 1),
            LinearConstraint(costs.T, -np.inf, 1),
        ],
        options={"mip_rel_gap": 0},
    )
    if result.status == 2:
        return None
    if not result.success:
        raise ValueError(result.message)
    return list(grid)[int(result.x.argmax())]
