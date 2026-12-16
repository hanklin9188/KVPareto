import json
import unittest
from pathlib import Path

from report_selective import gate, summarize
from selective_plan import select

ROOT = Path(__file__).parent / "results/selective"


class TestSelective(unittest.TestCase):
    def test_gate(self):
        self.assertTrue(gate(0.005, 0.0005, 0))
        self.assertFalse(gate(0.00501, 0, 0))
        self.assertFalse(gate(0, 0.00051, 0))
        self.assertFalse(gate(-0.01, -0.001, 1))

    def test_layout(self):
        g = json.loads((ROOT / "grid.json").read_text())
        r = select(g)
        self.assertEqual(len(r["eligible"]), 7)
        for p in r["plans"].values():
            for i, layer in enumerate(p):
                self.assertEqual(layer[1:], g["compact"][i][1:])
                if i not in r["eligible"]:
                    self.assertEqual(layer[0], 256)

    def test_published(self):
        self.assertEqual(
            summarize(ROOT), json.loads((ROOT / "summary.json").read_text())
        )


if __name__ == "__main__":
    unittest.main()
