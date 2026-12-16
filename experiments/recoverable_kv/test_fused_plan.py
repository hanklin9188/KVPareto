"""Regression checks for byte, vector and measured operation budgets."""

import json
import unittest
from pathlib import Path

from fused_layout import layout
from fused_plan import plans

ROOT = Path(__file__).parent / "results/fused"


class TestBudgets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = json.loads((ROOT / "fused_grid.json").read_text())["rows"]
        cls.results = plans(cls.grid)

    def test_measured_cost(self):
        for name, p in self.results.items():
            choices = []
            for row, spec in zip(self.grid, p["layout"], strict=True):
                (hit,) = [x for x in row if x["layout"] == spec]
                choices.append(hit)
            self.assertAlmostEqual(
                p["cost_us"], sum(x["pack_us"] + 127 * x["decode_us"] for x in choices)
            )
            self.assertAlmostEqual(
                p["capacity_ratio"], sum(x["bytes"] for x in choices) / (3584 * 2**20)
            )
            self.assertAlmostEqual(
                p["vector_ratio"], sum(x["vectors"] for x in choices) / (28 * 8192)
            )
            if name.startswith("gpu"):
                self.assertLessEqual(p["cost_us"], p["budget_us"] + 0.001)

    def test_tight(self):
        for name in ("quality_tight", "gpu_tight"):
            self.assertLessEqual(self.results[name]["capacity_ratio"], 0.35)
            self.assertLessEqual(self.results[name]["vector_ratio"], 0.55)
        self.assertLess(
            self.results["gpu_tight"]["cost_us"],
            self.results["quality_tight"]["cost_us"],
        )

    def test_compact_widths(self):
        plan = self.results["gpu_select"]["layout"]
        for actual, ref in zip(plan, layout(None, "fused3"), strict=True):
            self.assertEqual(actual[1:], ref[1:])


if __name__ == "__main__":
    unittest.main()
