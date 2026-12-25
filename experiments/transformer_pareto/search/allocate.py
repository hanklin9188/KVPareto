"""Discrete channel budget allocation using held-out training residuals."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def allocate(bank, units):
    choices = [0, 128, 256, 512, 1024]
    costs = np.array(
        [[0] + [bank[i, k, "output"][1] for k in choices[1:]] for i in range(28)]
    )
    matrix = np.vstack([np.kron(np.eye(28), np.ones(5)), np.tile(choices, 28)])
    rhs = np.r_[np.ones(28), units * 128]
    sol = milp(
        costs.ravel() * 1e7,
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, rhs, rhs),
    )
    if not sol.success:
        raise ValueError(sol.message)
    counts = np.array(choices)[sol.x.reshape(28, 5).argmax(1)]
    assert counts.sum() == units * 128
    return counts.tolist()
