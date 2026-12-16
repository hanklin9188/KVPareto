import unittest
from itertools import product

import numpy as np

from layer_solver import OPTIONS, select_measured, solve


class LayerTests(unittest.TestCase):
    def test_against_enumeration(self):
        e = np.random.default_rng(17).random((4, 4, 4))
        seen = []
        for cap in (12, 12, 14):

            def risk(p):
                return e[range(4), p].sum(0).max()

            expected = min(
                risk(p)
                for p in product(range(4), repeat=4)
                if sum(sum(OPTIONS[i]) for i in p) <= 4 * cap and list(p) not in seen
            )
            actual = solve(e, cap, seen)
            self.assertNotIn(actual, seen)
            self.assertAlmostEqual(risk(actual), expected)
            seen.append(actual)

    def test_empty_and_invalid(self):
        self.assertIsNone(solve(np.ones((2, 4, 1)), 7))
        with self.assertRaises(ValueError):
            solve(np.full((2, 4, 4), np.nan), 12)

    def test_minimax(self):
        e = np.array([[[0, 9], [5, 5], [8, 8], [0, 0]]])
        self.assertEqual(solve(e, 12), [1])
        self.assertEqual(solve(e, 12, [[1]]), [2])

    def test_native_constraints(self):
        ok = {
            "tps": 100,
            "bytes": 60,
            "stress_kl": 0.002,
            "batches": [{"nll_delta": 0.004}],
        }
        grid = {
            "size": {**ok, "tps": 200, "bytes": 61},
            "ppl": {**ok, "tps": 300, "batches": [{"nll_delta": 0.005}]},
            "kl": {**ok, "tps": 400, "stress_kl": 0.00201},
        }
        self.assertIsNone(select_measured(grid, 100))
        grid.update(slow={**ok, "tps": 90}, fast=ok)
        self.assertEqual(select_measured(grid, 100), "fast")

    def test_published_trials(self):
        from layer_report import MODELS, ROOT, audit, read

        expected = read(ROOT / "summary.json")
        for model in MODELS:
            self.assertEqual(audit(ROOT / model, model), expected[model])
