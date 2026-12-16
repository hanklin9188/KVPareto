"""Small exact oracles for the three-budget selection problem."""

import itertools
import json
import unittest

from mixed_plan import solve
from predictive_plan import BASE, FIELDS, costs, metrics, search
from retrieval_audit import audit, bound


def row():
    return [
        {
            "opt": i,
            "k": 16,
            "v": 16,
            "delay": 0,
            "bytes": b,
            "us": t,
            "predictive": d,
            "risk": r,
        }
        for i, (b, t, d, r) in enumerate(
            [(100, 100, 0, 0), (60, 60, 1, 6), (60, 60, 3, 1), (30, 120, 0.1, 0)]
        )
    ]


class TestPlan(unittest.TestCase):
    def test_published_layouts(self):
        folder = BASE.parent / "predictive"
        rows = costs(folder)
        self.assertEqual(len(rows), 28)
        expected = {(0, 16, 16, 0)} | {
            (7, k, v, delay)
            for k, v, delay in itertools.product((4, 8, 16), (4, 8, 16), (0, 3))
            if (k, v) != (16, 16)
        }
        for layer in rows:
            self.assertEqual(len(layer), len(expected))
            self.assertEqual(
                {(x["opt"], x["k"], x["v"], x["delay"]) for x in layer}, expected
            )
        for mode, plan in zip(
            ("predictive", "guarded"), search(rows, 0.60, 0.78), strict=True
        ):
            saved = json.loads((folder / mode / "allocation.json").read_text())
            self.assertEqual(saved, {key: plan[key] for key in FIELDS})

    def test_oracle(self):
        rows = [row(), row()]
        raw, guard = search(rows, 0.6, 0.6, 7.0)
        self.assertEqual(raw["risk"], 12.0)
        self.assertEqual(guard["risk"], 7.0)
        feasible = [
            sum(o["predictive"] for o in c)
            for c in itertools.product(*rows)
            if all(
                sum(o[k] for o in c) <= b
                for k, b in (("bytes", 120), ("us", 120), ("risk", 7))
            )
        ]
        self.assertEqual(metrics(rows, guard)["predictive"], min(feasible))
        self.assertEqual(search(rows, 0.6, 0.6, 12)[1]["predictive"], raw["predictive"])

    def test_fail_closed(self):
        for epsilon in [-1, float("nan"), float("inf"), 1]:
            with self.assertRaises(ValueError):
                solve([row(), row()], 0.6, 0.6, "predictive", epsilon=epsilon)
        with self.assertRaisesRegex(ValueError, "minimum"):
            search([row(), row()], 0.6, 0.6, 1)
        with self.assertRaises(ValueError):
            search([row()], 0.1, 0.1)

    def test_gate(self):
        self.assertAlmostEqual(bound(0, 37), 1 - 0.05 ** (1 / 37))
        self.assertEqual(bound(0, 0), 1)
        self.assertEqual(bound(5, 5), 1)
        for hits, expected in [(0, False), (37, False), (59, True)]:
            summary = {"modes": {"dense": {"correct": hits}, "guarded": {"losses": 0}}}
            self.assertEqual(audit(summary, 0.05)["passed"], expected)

    def test_dense(self):
        _, guard = search([row()], 1, 1, 0)
        self.assertEqual(guard["plan"], [0])


if __name__ == "__main__":
    unittest.main()
