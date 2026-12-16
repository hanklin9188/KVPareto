import unittest

from portable_lazy import calibrate
from portable_report import audit, paired
from portable_search import MODES, NAMES, ROOT, read, select


class NativeSearch(unittest.TestCase):
    def test_locked_replay(self):
        for name in NAMES:
            folder = ROOT / name
            grid = folder / "validation"
            calls = []
            actual = calibrate(grid, grid, calls.append)
            self.assertEqual(actual, read(folder / "locked.json")["stress"])
            self.assertEqual(calls, ["dense"] + [x["mode"] for x in actual["trace"]])
            self.assertEqual(audit(folder, name), read(ROOT / "summary.json")[name])

    def test_independent_native_rerun(self):
        for name in NAMES:
            grid = ROOT / name / "validation"
            folder = ROOT / "lazy" / name
            calls = []
            result = calibrate(grid, folder, calls.append)
            self.assertEqual(result, read(folder / "lazy.json"))
            self.assertEqual(
                result["winner"], read(ROOT / name / "locked.json")["stress"]["winner"]
            )
            self.assertEqual(
                set(calls),
                {p.stem.split("_")[-1] for p in folder.glob("serving_*.json")},
            )

    def test_no_dominance_pruning(self):
        costs = {m: {"bytes": 50, "total_s": i + 1} for i, m in enumerate(MODES)}
        costs["dense"] = {"bytes": 100}

        def measure(m):
            return {
                "batches": [{"nll_delta": 0.006 if m == "k8v8" else 0}],
                "stress_kl": 0.001,
            }

        self.assertEqual(select(costs, measure)["winner"], "k8v4")
        self.assertEqual(
            select(costs, measure, capacity=0.49), {"winner": None, "trace": []}
        )
        with self.assertRaises(ValueError):
            select(costs, measure, capacity=0)
        self.assertIsNone(
            select(costs, lambda m: dict(measure(m), stress_kl=0.003))["winner"]
        )

    def test_held_out_failure(self):
        a = audit(ROOT / "smol", "smol")
        self.assertLess(a["test"]["max_kl"], 0.002)
        self.assertGreater(a["test"]["stress_kl"], 0.002)
        self.assertFalse(a["gate"])

    def test_misaligned_probe(self):
        ref = read(ROOT / "llama/test/probe_dense.json")
        with self.assertRaises(AssertionError):
            paired(ref, ref[::-1])
