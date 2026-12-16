import unittest

from flagship_report import ARMS, BATCHES, read
from residency_report import FIXED, ROOT, audit, window


def stream(t0):
    return [t0 + i / 100 for i in range(128)]


class DecodeWindow(unittest.TestCase):
    def test_staggered(self):
        r = window({"times": [stream(0), stream(0.23)]})
        self.assertEqual(r["tokens"], 128)
        self.assertAlmostEqual(r["tps"], 200)
        self.assertGreater(r["start"], 0.23)

    def test_queued(self):
        r = window({"times": [stream(0), stream(2)]})
        self.assertEqual(r["active"], 1)
        self.assertEqual(r["tokens"], 64)
        self.assertAlmostEqual(r["tps"], 100)

    def test_partial_overlap(self):
        with self.assertRaises(ValueError):
            window({"times": [stream(0), stream(0.85)]})

    def test_archived(self):
        for a in ARMS:
            for b in BATCHES:
                for r in read(FIXED / f"{a}_{b}.json").get("runs", []):
                    t = window(r)
                    self.assertGreater(t["start"], max(x[0] for x in r["times"]))
                    self.assertEqual(
                        t["active"], sum(t["end"] < x[-1] for x in r["times"])
                    )

    @unittest.skipUnless((ROOT / "summary.json").exists(), "requires measurements")
    def test_published(self):
        summary = read(ROOT / "summary.json")
        for a in ARMS:
            for b in BATCHES:
                name = f"{a}_{b}.json"
                prev = read(FIXED / name)
                if "status" not in prev:
                    self.assertEqual(summary[a][str(b)], audit(read(ROOT / name), prev))


if __name__ == "__main__":
    unittest.main()
