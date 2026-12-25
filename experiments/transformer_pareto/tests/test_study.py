import unittest

import torch
from torch import nn

from compression.layout import fit, shrink
from compression.weights import Packed, pack, unpack
from search.allocate import allocate
from search.choose import solve, stats


class Study(unittest.TestCase):
    def test_exact_merge(self):
        z = torch.tensor([[1.0, 2.0, 0.0], [2.0, 4.0, 3.0]] * 4)
        layout, risk = fit(z, torch.tensor([1.0, 5.0, 9.0]), 1, "output")
        self.assertAlmostEqual(risk, 0)
        m = nn.Module()
        m.down_proj = nn.Linear(3, 6, bias=False)
        m.gate_up_proj = nn.Linear(6, 6, bias=False)
        before = m.down_proj(z)
        shrink(m, layout)
        torch.testing.assert_close(before, m.down_proj(z[:, layout[0]]))
        self.assertEqual(m.gate_up_proj.weight.size(0), 4)

    def test_pack(self):
        w = torch.randn(64, 256)
        w[0] = 0
        for b in (4, 8):
            q, s = pack(w, b)
            self.assertEqual(q.nbytes, w.numel() * b // 8)
            err = (unpack(q, s, b) - w).abs()
            self.assertTrue((err <= s.repeat_interleave(128, 1) * 0.501).all())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused(self):
        for bits in (4, 8):
            m = Packed(torch.randn(128, 256, device="cuda", dtype=torch.bfloat16), bits)
            for n in [1, 4, 73]:
                x = torch.randn(n, 256, device="cuda", dtype=torch.bfloat16)
                y = x @ unpack(m.q, m.scale, bits).T
                torch.testing.assert_close(m(x), y, rtol=0.02, atol=0.13)

    def test_budget(self):
        bank = {
            (i, k, "output"): (None, (i + 1) * k)
            for i in range(28)
            for k in (128, 256, 512, 1024)
        }
        self.assertEqual(allocate(bank, 1), [128] + [0] * 27)

    def test_reject(self):
        base = {
            "peak_mib": 1,
            "ttft_ms": 1,
            "robust_pct": 0,
            "robust_kl": 0,
            "lost": 0,
            "tps": 5,
        }
        r = {"a": base, "b": dict(base, tps=9, robust_kl=0.003)}
        self.assertEqual(solve(r, 2, 2), "a")
        self.assertIsNone(solve(r, 0.1, 2))

    def test_leave_one_out(self):
        r = {"ppl": 1, "hits": [True, True], "windows": [[0, 0, 1], [0, 0, 1]]}
        d = dict(r, hits=[False, True], windows=[[0, 0.003, 1], [0, 0, 1]])
        x = stats(d, r)
        self.assertEqual(x["lost"], 0.5)
        self.assertEqual(x["robust_kl"], 0.003)


class Geometry(unittest.TestCase):
    def test_metric(self):
        from compression.metric import fit_metric, weighted

        torch.manual_seed(91)
        h, g, w = torch.randn(80, 8), torch.randn(80, 8), torch.randn(8, 20)
        _, s, d = fit_metric(h, g, w, 4)
        self.assertTrue((d > 0).all() and (s > 0).all())
        z = torch.randn(80, 20)
        for weights in (s, d):
            keep, drop, dest, alpha = weighted(z, weights, 3)
            a = z[:, keep[dest]]
            b = z[:, drop]
            scale = weights.expand_as(z)[:, drop]
            self.assertLessEqual(
                float(((b - alpha * a).square() * scale).sum()),
                float((b.square() * scale).sum()),
            )

    def test_menu(self):
        from search.menu import menu

        self.assertEqual(len(menu()), 64)
        for k, plan in menu().items():
            if k.startswith("qc7_"):
                self.assertEqual(plan, dict(menu()[k[4:]], kv=True))
