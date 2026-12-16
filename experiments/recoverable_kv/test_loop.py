import unittest

import numpy as np

from loop_report import ROOT, allocate, layer_counts, native, retrieval_stats, trial
from native_loop import choose, evaluate, read
from qc_design import design
from qc_solve import LIMITS
from sparse_interactions import infer


class LoopTest(unittest.TestCase):
    def test_sparse_mask(self):
        ids = np.arange(32)
        values = np.random.default_rng(91).normal(size=(64, 3))
        a, _ = infer(ids, values, 6, True)
        values[32:] = np.nan
        b, terms = infer(ids, values, 6, True)
        np.testing.assert_allclose(a, b)
        self.assertTrue(all(len(t) <= 11 for t in terms))

    def test_rejection_does_not_ban_neighbours(self):
        table = design()
        calls = []

        def check(k):
            calls.append(k)
            return [0, 0.01 if k == "63" else 0.001]

        pick, trace = choose(table, {"stable": ["63", "31"]}, check)
        self.assertEqual(calls, ["63", "31"])
        self.assertEqual(pick, "31")
        self.assertEqual(len(trace), 2)
        self.assertEqual(choose(table, {"stable": []}, check), (None, []))

    def test_native_gate(self):
        def batch(kls):
            return {
                "blocks": [
                    {"hash": str(i), "ppl": 12.0, "kl": v} for i, v in enumerate(kls)
                ]
            }

        dense = batch([0, 0])
        x = batch([0.001, 0.0021])
        self.assertGreater(evaluate(x, dense, dense)[1], LIMITS[1])
        x["blocks"][0]["hash"] = "wrong"
        with self.assertRaises(AssertionError):
            evaluate(x, dense, dense)

    def test_frozen_native(self):
        result = native()
        self.assertEqual(result["selection"]["primary"], "31")
        self.assertEqual(result["selection"]["reserve"], ["7"])
        self.assertTrue(result["confirm"]["7"]["language_pass"])
        self.assertTrue(result["test"]["7"]["language_pass"])
        self.assertFalse(result["test"]["31"]["language_pass"])
        self.assertLess(result["test"]["31"]["kl"], LIMITS[1])

    def test_paired_retrieval(self):
        old = retrieval_stats(ROOT, "31")
        new = retrieval_stats(ROOT, "7")
        self.assertEqual((old["eligible"], new["eligible"]), (78, 78))
        self.assertEqual(len(old["lost"]), 3)
        self.assertEqual(new["lost"], [])
        self.assertEqual(new["hits"], 79)

    def test_allocation(self):
        for n in (16, 28, 32):
            self.assertEqual(layer_counts(n)[63], n)
            self.assertEqual(allocate(np.ones(192, dtype=bool), n), 191)
        valid = np.zeros(192, dtype=bool)
        valid[[0, 63, 127]] = True
        self.assertEqual(allocate(valid, 16), 127)

    def test_transfer(self):
        for name in ("qwen", "llama", "smol"):
            base = ROOT / "transfer"
            d = trial(read(base / f"{name}.json"), read(base / f"{name}-stress.json"))
            self.assertTrue(d["selected"]["mean_pass"])
            self.assertFalse(d["all_4_4"]["mean_pass"])


if __name__ == "__main__":
    unittest.main()
