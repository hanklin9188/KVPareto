import itertools
import json
import unittest

import numpy as np

from qc_design import ACTIONS, COUNT, ROOT, design
from qc_solve import (
    LIMITS,
    K,
    approximation,
    decide,
    forbidden,
    minimum_cover,
    optimize,
    vector,
)
from report_qc import report, upper


class TestQC(unittest.TestCase):
    def test_published_baselines(self):
        result = report(ROOT / "qc")
        changes = result["qc_change_pct"]
        dense = changes["dense"]
        for key, expected in (("tps", 22.80), ("decode_tps", 40.89), ("MiB", -49.11)):
            self.assertAlmostEqual(dense[key], expected, places=2)
        self.assertAlmostEqual(changes["compact"]["tps"], 4.25, places=2)
        self.assertLess(dense["ppl"], 0.5)
        self.assertGreater(changes["compact"]["ppl"], 0.5)
        self.assertFalse(result["release_gate"])

    def test_interactions(self):
        v = np.random.default_rng(42).normal(size=(COUNT, 3))
        np.testing.assert_allclose(approximation(v, K), v, atol=1e-12)

    def test_exact_cuts(self):
        rng = np.random.default_rng(61)
        for rate in (0, 0.1, 0.4, 0.8, 1):
            bad = rng.random(COUNT) < rate
            cuts = minimum_cover(bad, forbidden(bad))
            for i in range(COUNT):
                self.assertEqual(bad[i], any(i & m == v for m, v in cuts))

    def test_independent_blocks(self):
        keys = [i for action in ACTIONS for i in action]
        self.assertEqual(len(keys), len(set(keys)))
        costs = design()
        for dim in ("bytes", "us"):
            v = np.array([costs[str(i)][dim] for i in range(COUNT)])
            np.testing.assert_allclose(approximation(v[:, None], 1).ravel(), v)

    def test_tight_escape(self):
        v = np.ones((COUNT, 3))
        m = design()
        self.assertIsNone(optimize(m, v, np.ones(3), 0.6)[0])
        self.assertEqual(optimize(m, v, np.zeros(3), 0.35)[0], "tight")
        self.assertIsNone(optimize(m, v, np.zeros(3), 0.2)[0])

    def test_release_bound(self):
        self.assertEqual(upper(0, 0), 1)
        self.assertLess(upper(0, 59), 0.05)
        self.assertGreater(upper(1, 70), 0.05)

    def test_frozen(self):
        root = ROOT / "qc"
        d = decide(json.loads((root / "cal.json").read_text()))
        self.assertEqual(d, json.loads((root / "decision.json").read_text()))
        bad = np.array(
            [np.any(vector(d["calibration"][str(i)]) > LIMITS) for i in range(COUNT)]
        )
        cuts = forbidden(bad)
        optimal = minimum_cover(bad, cuts)
        self.assertEqual(len(optimal), 9)
        for smaller in itertools.combinations(cuts, len(optimal) - 1):
            self.assertTrue(
                any(
                    bad[i] and not any(i & m == v for m, v in smaller)
                    for i in range(COUNT)
                )
            )


if __name__ == "__main__":
    unittest.main()
