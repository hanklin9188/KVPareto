"""Quality and latency gates for the two measured QC7 schedules."""

import os
import unittest

from unified_report import ROOT, optimize, summarize


class Selection(unittest.TestCase):
    def test_published(self):
        report = summarize(ROOT)
        self.assertEqual(report["selected"], "tile")
        self.assertEqual(set(report["rows"]), {"tile", "split"})
        for row in report["rows"].values():
            self.assertEqual(row["agreement"], 1)
            self.assertEqual(row["ppl_growth"], 0)
            self.assertEqual(row["interactive_100"], 6)

    def test_reject_violation(self):
        rows = summarize(ROOT)["rows"]
        for key, value in [
            ("agreement", 0.998),
            ("worst_gap", 101),
            ("max_peak", 15),
            ("max_kl_mean", 0.003),
            ("ppl_growth", 0.006),
        ]:
            bad = dict(rows["tile"], **{key: value})
            self.assertIsNone(optimize({"tile": bad}))
            self.assertEqual(optimize({"tile": bad, "split": rows["split"]}), "split")


@unittest.skipUnless(
    os.environ.get("UNIFIED_SMOKE") == "1", "requires model and measurements"
)
class Serving(unittest.TestCase):
    def test_real_stream(self):
        import os
        from pathlib import Path

        from snapshot import tokens_from_file
        from unified_report import ROOT
        from unified_serve import UnifiedQC7

        app = UnifiedQC7(Path(os.environ.get("OUT", ROOT)))
        ids = tokens_from_file(
            Path(os.environ["DATA"]) / "wikitext-test.arrow",
            app.engine.tokenizer,
            24 * 8193,
        ).view(24, -1)[:, :8064]

        def cancel(batch):
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            app.generate(ids, cancel)
        pairs = [[] for _ in range(24)]

        def emit(batch):
            for i, t in batch:
                pairs[i].append(t)

        result = app.generate(ids, emit)
        self.assertEqual(result, pairs)
        self.assertTrue(all(len(s) == 128 for s in pairs))


if __name__ == "__main__":
    unittest.main()
