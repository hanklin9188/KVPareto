import unittest

import numpy as np

from output_select import accept, catalogue, choose


class Selection(unittest.TestCase):
    def test_equal_size(self):
        rows = catalogue(3)
        self.assertEqual(len(rows), 17)
        self.assertEqual(len({tuple(x) for x in rows}), 17)
        x = np.ones((8, len(rows)))
        x[:, 3] = 0  # invalid budget
        x[:4, -2] = 0.1
        x[4:, -2] = 1.1
        x[:, -1] = 0.8
        self.assertEqual(choose(x, 3), len(rows) - 1)
        x[0, 1] = float("nan")
        with self.assertRaises(ValueError):
            choose(x, 3)

    def test_abstain(self):
        a = {"worst_pct": 0.4, "stress_kl": 0.001, "tps": 10, "kl": 0.001, "ppl": 15}

        def compare(a, b):
            return accept({"fixed": a, "swap": b})

        self.assertEqual(compare(a, {**a, "kl": 0.0009}), "swap")
        for field in ("ppl", "kl", "worst_pct", "stress_kl", "tps"):
            self.assertEqual(
                compare(a, {**a, field: 9 if field == "tps" else 30}), "fixed"
            )
        self.assertIsNone(compare({**a, "stress_kl": 0.003}, {**a, "worst_pct": 0.6}))

    def test_audit(self):
        import json

        from output_report import MODELS, ROOT, audit, read

        summary = read(ROOT / "summary.json")
        for name, (n, _, _) in MODELS.items():
            self.assertEqual(
                json.loads(json.dumps(audit(ROOT / name, n))), summary[name]
            )
