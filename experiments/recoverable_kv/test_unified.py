"""Schedule invariants and a direct check of both branches of the joint kernel."""

import os
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from unified_plan import Replay, boundaries, profile, select
from unified_report import optimize


class Plans(unittest.TestCase):
    def test_profile(self):
        rows = [{"times_ms": [np.cumsum([10.0, 1.0] + [60.0] * 92 + [20.0] * 34)]}] * 4
        costs = profile(rows, "tile")
        self.assertEqual(costs.shape, (3, 23, 4))
        self.assertTrue((costs == 60).all())
        self.assertEqual(profile(rows, "mixed")[0, 0, 0], 1)

    def test_choose(self):
        costs = {"fast": np.full((3, 1, 2), 90.0), "short": np.full((3, 1, 4), 60.0)}
        self.assertEqual(select(costs, 1, 100, 100), "fast")
        self.assertEqual(select(costs, 1, 70, 100), "short")
        self.assertEqual(select(costs, 1, 55, 100), "short")

    def test_cuts(self):
        cost = np.tile([55, 55, 77, 77], (3, 1))
        cuts = boundaries(cost, 23)
        self.assertEqual(len(cuts), 3)
        self.assertTrue(cuts[0] < 28 < cuts[1] < cuts[-1] == 56)
        self.assertEqual(boundaries(cost, 23, 60), [14, 28, 42, 56])
        r = Replay([cuts, "tile"])
        self.assertEqual(r.choose(None), (4032, 28, "balanced"))
        self.assertEqual(r.cuts, cuts)
        self.assertEqual(r.choose(None), (4032, 14, "split"))

    def test_filter(self):
        a = {
            "max_peak": 13.0,
            "max_kl_mean": 0.0001,
            "ppl_growth": 0.001,
            "agreement": 1.0,
            "worst_gap": 92.0,
            "goodput": 0.7,
        }
        b = dict(a, goodput=0.9, agreement=0.98)
        self.assertIsNone(optimize({"b": b}))
        self.assertEqual(optimize({"a": a, "b": b}), "a")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class Joint(unittest.TestCase):
    def test_ragged_prefix_and_packed_page(self):
        from flash_attn import flash_attn_func
        from nanovllm.recoverable.stream import StreamWindow

        from unified_pod import joint

        torch.manual_seed(123)

        def rand(n, h):
            return torch.randn(n, h, 128, device="cuda", dtype=torch.bfloat16)

        def ints(*x):
            return torch.tensor(x, device="cuda", dtype=torch.int32)

        window = StreamWindow(
            SimpleNamespace(max_num_seqs=2, max_model_len=1024), ints(0, 1), 8, 8
        )
        window.seal(rand(780, 8), rand(780, 8), ints(0, 780), None)
        r = window.prepare_decode(rand(2, 16), rand(2, 8), rand(2, 8), ints(781, 0))
        ref = r.run().bfloat16().clone()
        q, k, v = rand(91, 16), rand(153, 8), rand(153, 8)
        expected = flash_attn_func(q[None], k[None], v[None], causal=True)[0]
        r.o.fill_(torch.nan)
        prompt, decode = joint(q, k, v, r)
        torch.testing.assert_close(prompt, expected, atol=0.016, rtol=0.01)
        torch.testing.assert_close(decode[:1], ref[:1], atol=0, rtol=0)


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
