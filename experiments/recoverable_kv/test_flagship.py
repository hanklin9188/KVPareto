import json
import unittest

from flagship_report import ROOT, audit, metrics, summarize


class Cohort(unittest.TestCase):
    def test_first_to_last(self):
        t = [[s + j * 0.01 for j in range(128)] for s in (0.1, 1.6)]
        r = metrics(
            {"times": t, "seconds": t[-1][-1], "sent": [0, 0], "peak_mib": 8888}, 2
        )
        self.assertEqual(r["good"], 1)
        self.assertEqual(r["first_after_finish"], 1)
        self.assertEqual(r["slo_pct"], 50)
        self.assertAlmostEqual(r["tpot_ms"], 10)
        self.assertAlmostEqual(r["decode"], 254 / 2.77)
        self.assertAlmostEqual(r["good_tps"], 128 / 2.87)

    def test_missing_run(self):
        with self.assertRaises(AssertionError):
            summarize({"batch": 4, "runs": [{}] * 4, "warmup": [1, 2]})

    def test_stall(self):
        t = [0.3 + j * 0.005 + (0.2 if j >= 4 else 0) for j in range(128)]
        r = metrics({"times": [t], "seconds": t[-1], "sent": [0], "peak_mib": 8000}, 1)
        self.assertEqual(r["good"], 0)
        self.assertAlmostEqual(r["worst_ms"], 205)

    @unittest.skipUnless((ROOT / "summary.json").exists(), "requires published results")
    def test_committed(self):
        self.assertEqual(audit(ROOT), json.loads((ROOT / "summary.json").read_text()))
