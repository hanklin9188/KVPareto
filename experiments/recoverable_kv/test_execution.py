import unittest

from execution_policy import audit
from execution_select import ROOT, metrics, read, select, summarize
from execution_serve import resolve


class PolicyTest(unittest.TestCase):
    def test_late_wave_gap(self):
        d = {
            "ttft_ms": [100, 500],
            "step_ms": [5] * 127,
            "seconds": 1.2,
            "tps": 8 * 128 / 1.2,
            "decode_tps": 1600,
        }
        r = metrics(
            {
                "w": 4,
                "b": 8,
                "samples": [d] * 4,
                "mode": "qc",
                "kv": 1,
                "peak_reserved": 10,
            }
        )
        self.assertEqual(r["gap95"], 5)
        self.assertEqual(r["gap_max"], 405)

    def test_reject_speed_without_quality(self):
        safe = {
            "ttft": 1300,
            "gap95": 12,
            "gap_max": 350,
            "reserved_gib": 8,
            "worst_pct": 0.5,
            "stress_kl": 0.002,
            "tps": 300,
        }
        for field, limit in [
            ("ttft", 4510),
            ("gap95", 28),
            ("reserved_gib", 14.2),
            ("worst_pct", 0.51),
            ("stress_kl", 0.00201),
        ]:
            self.assertEqual(
                select({"a": safe, "b": {**safe, field: limit, "tps": 500}}), "a"
            )
        self.assertIsNone(select({"a": safe}, max_stall=100))
        with self.assertRaises(ValueError):
            select({"a": {**safe, "tps": float("inf")}})

    def test_reproduce(self):
        summary = summarize(ROOT)
        self.assertEqual(summary, read(ROOT / "summary.json"))
        self.assertEqual(summary["choices"], read(ROOT / "choices.json"))
        verified = audit(ROOT, summary)
        self.assertEqual(verified, read(ROOT / "verification.json"))
        for name, key in summary["choices"].items():
            if key and all(v["pass"] for v in verified[key].values()):
                self.assertEqual(resolve(ROOT, name), summary["grid"][key])
            else:
                with self.assertRaises(ValueError):
                    resolve(ROOT, name)
