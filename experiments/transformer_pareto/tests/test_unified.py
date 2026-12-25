import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from unified import run
from unified.geometry import features, fit, grams
from unified.layouts import combinations, families, label, plan
from unified.optimizer import evaluate, propose
from unified.repair import repair


class Unified(unittest.TestCase):
    def test_plans(self):
        for size in ("quick", "full"):
            blocks = families(size)
            for names in combinations(blocks):
                p = plan(names, blocks)
                self.assertEqual(bool(p.get("kv")), bool(set(names) & blocks[0].keys()))
        with self.assertRaises(ValueError):
            plan(("mlp4", "mlp8"), blocks)

    def test_metric(self):
        torch.manual_seed(3)
        h = torch.randn(40, 16)
        g = fit(h, torch.randn_like(h), 4)
        x = torch.randn(40, 32).log_softmax(-1)
        y = torch.randn_like(x).log_softmax(-1)
        a = features(h, h + 1, x, y, g)
        b = features(h, h - 1, x, y, g)
        matrices = grams([a, b], [0.001, 0.002])
        for k, v in matrices.items():
            self.assertGreaterEqual(np.linalg.eigvalsh(v).min(), -1e-8)
            self.assertTrue(np.allclose(np.diag(v), [0.001, 0.002]))
            self.assertEqual(v[0, 1] > 0, k == "fisher")

    def test_repair(self):
        torch.manual_seed(3)
        z = torch.randn(64, 10)
        z[:, 8:] = z[:, :2]
        w = torch.randn(6, 10)
        a, b = repair(
            z,
            w,
            (
                torch.arange(8),
                torch.arange(8, 10),
                torch.tensor([1, 0]),
                torch.zeros(2),
            ),
            2,
        )
        target = z[:, 8:] @ w[:, 8:].T
        self.assertLess((z[:, :8] @ a.T @ b.T - target).norm(), target.norm() * 0.01)

    def test_cross(self):
        blocks = [{"a": {}}, {"b": {}}]
        base = {
            "seconds": 1,
            "peak_mib": 10,
            "ttft_ms": 100,
            "robust_pct": 0,
            "robust_kl": 0,
            "lost": 0,
        }
        m = {
            (): base,
            ("a",): dict(base, seconds=0.9, robust_kl=0.0012),
            ("b",): dict(base, seconds=0.8, robust_kl=0.0012),
        }
        self.assertIsNone(propose(blocks, m, np.zeros((2, 2)), 20, 200))
        g = np.array([[0.0012, -0.0004], [-0.0004, 0.0012]])
        self.assertEqual(propose(blocks, m, g, 20, 200), ("a", "b"))
        self.assertAlmostEqual(evaluate(blocks, m, g, ("a", "b"))["robust_kl"], 0.0016)
        m["a", "b"] = base
        self.assertAlmostEqual(
            evaluate(blocks, m, None, ("a", "b"))["robust_kl"], 0.0024
        )
        self.assertIsNone(propose(blocks, m, g, 20, 200))

    def test_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run.save(
                root / "protocol.json", {"mode": "quick", "budget": 100, "ttft": 200}
            )

            def mock(script, cmd, mode, b, split, *names):
                if split == "test":
                    self.assertTrue((root / "frozen-b1.json").exists())
                folder = root / f"{split}-b{b}-{mode}"
                folder.mkdir(exist_ok=True)
                n = label(names)
                kl = 0.0001 * len(names)
                d = {
                    "name": n,
                    "plan": plan(names, families(mode)),
                    "signature": "same",
                    "split": split,
                    "batch": 1,
                    "full": False,
                    "runs": [{"seconds": 1 - 0.04 * len(names)}],
                    "tps": 10 + len(names),
                    "peak_mib": 20,
                    "ttft_ms": 5,
                    "ppl": 1,
                    "kl": kl,
                    "windows": [[0, kl, 1]],
                    "hits": [True],
                    "decode": 15,
                    "kv_mib": 3,
                    "agreement": 1,
                }
                run.save(folder / f"{n}.json", d)
                if len(names) == 1:
                    torch.save(
                        {
                            k: torch.ones(2) if k != "eps" else 0.001
                            for k in ("residual", "static", "dynamic", "fisher", "eps")
                        },
                        folder / f"{n}.pt",
                    )

            with (
                patch.object(run, "OUT", root),
                patch.object(run, "execute", side_effect=mock),
            ):
                run.study("quick", 1, 1, 100, 200)
            with (
                patch.object(run, "OUT", root),
                patch.object(run, "execute", side_effect=AssertionError),
            ):
                run.study("quick", 1, 1, 100, 200)
            self.assertTrue(json.loads((root / "frozen-b1.json").read_text())["winner"])
            self.assertIn("KL", (root / "review/index.html").read_text())
