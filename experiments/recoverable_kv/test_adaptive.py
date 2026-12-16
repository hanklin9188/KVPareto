import json
import unittest

import numpy as np

from adaptive_search import search
from adaptive_study import (
    audit,
    features,
    monotone_certificate,
    predict,
    replay,
    spectrum,
)
from qc_design import COUNT, ROOT, design
from qc_solve import FULL, LIMITS


class TestAdaptive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((ROOT / "qc/decision.json").read_text())
        cls.table = design()
        cls.y = np.array(
            [1 if str(i) in cls.plan["stable"] else -1 for i in range(COUNT)]
        )

    def test_live(self):
        live = json.loads((ROOT / "adaptive/adaptive.json").read_text())
        audit(live, json.loads((ROOT / "qc/cal.json").read_text()))
        self.assertEqual([r["name"] for r in live["trace"]], ["tight", "63", "31"])
        self.assertEqual(set(live["retrieval"][0]["answers"]), {"0", "31"})

    def test_independent_exhaustion(self):
        for kl in (0.001, 0.0012, 0.0014, 0.0016, 0.0018, 0.002, 0.0022, 0.0024):
            limits = LIMITS.copy()
            limits[1] = kl
            values = self.plan["worst"]
            name, trace = search(self.table, values.__getitem__, limits=limits)
            costs = [
                self.table[k]["us"] for k, v in values.items() if np.all(v <= limits)
            ]
            self.assertEqual(len(trace), len({t["name"] for t in trace}))
            if costs:
                self.assertAlmostEqual(self.table[name]["us"], min(costs))
            else:
                self.assertIsNone(name)
                self.assertEqual(len(trace), 65)

    def test_boundaries(self):
        self.assertLess(max(row["bytes"] for row in self.table.values()), 0.6 * FULL)
        self.assertEqual(
            search(self.table, lambda _: self.fail(), capacity=0.1), (None, [])
        )
        for bad in ([0, 0], [np.nan, 0, 0]):
            with self.assertRaises(ValueError):
                search(self.table, lambda _, v=bad: v)

    def test_nonmonotonicity(self):
        proof = monotone_certificate(self.y)
        self.assertEqual(len({v for pair in proof["pairs"] for v in pair}), 30)
        for i, j in proof["pairs"]:
            self.assertEqual(i & j, i)
            self.assertLess(self.y[i], self.y[j])
        y = self.y.copy()
        y[proof["edits"]] *= -1
        for i in range(COUNT):
            self.assertTrue(all(y[i] >= y[j] for j in range(COUNT) if i & j == i))

    def test_both_error_directions(self):
        perm = np.random.default_rng(0).permutation(np.arange(1, COUNT))
        labels = np.full(COUNT, -1)
        labels[perm[:16]] = 1
        for sign, expected in [(1, [0, 16]), (-1, [16, 0])]:
            for records in replay(sign * labels, 0).values():
                self.assertTrue(all(pair == expected for pair in records))

    def test_mask_and_spectrum(self):
        x = features(2)
        ids = np.arange(8)
        alt = self.y.copy()
        alt[8:] *= -1
        np.testing.assert_array_equal(predict(x, alt, ids), predict(x, self.y, ids))
        mass = spectrum(x[:, [1, -1]])
        np.testing.assert_allclose(mass, [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]])


if __name__ == "__main__":
    unittest.main()
