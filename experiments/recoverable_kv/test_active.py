"""Active slot addressing, graph selection and fixed-cohort streaming checks."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from active_graph import bucket
from active_report import LIMITS, ROOT, choose


class Selection(unittest.TestCase):
    def test_buckets(self):
        self.assertEqual(
            [bucket(n) for n in range(1, 25)],
            [1] + [4] * 3 + [8] * 4 + [16] * 8 + [24] * 8,
        )
        for n in (0, 25):
            with self.assertRaises(ValueError):
                bucket(n)

    def test_joint(self):
        a = {**LIMITS, "goodput": 0.6}
        b = {**a, "goodput": 0.8}
        self.assertEqual(choose({"fixed_split": a, "active_tile": b}), "active_tile")
        for key in LIMITS:
            bad = {**b, key: LIMITS[key] * 1.1}
            self.assertEqual(
                choose({"fixed_split": a, "active_tile": bad}), "fixed_split"
            )
            self.assertIsNone(choose({"active_tile": bad}))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Addressing(unittest.TestCase):
    def test_reordered_slots_and_padding(self):
        from nanovllm.recoverable.stream import StreamWindow

        from fused_page import FusedWindow

        torch.manual_seed(1337)

        def rand(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

        slots = torch.arange(4, device="cuda")
        config = SimpleNamespace(max_num_seqs=4, max_model_len=8192)
        cu = torch.arange(5, device="cuda", dtype=torch.int32) * 8064
        for layout in (None, [192, 8, 8, 0], [128, 8, 4, 3]):
            w = (
                StreamWindow(config, slots, 8, 8)
                if not layout
                else FusedWindow(slots, layout, {"query_hash": rand(8, 128, 16)})
            )
            w.seal(rand(4 * 8064, 8, 128), rand(4 * 8064, 8, 128), cu, None)
            q, k, v = rand(4, 16, 128), rand(4, 8, 128), rand(4, 8, 128)
            lengths = torch.tensor([0, 8065, 0, 8065], device="cuda", dtype=torch.int32)
            order = torch.tensor([3, 1, 0], device="cuda")
            edge = w.edges if layout else (w.reader.cache.k, w.reader.cache.payload)
            before = [t.clone() for t in edge]
            reference = w.decode(q, k, v, lengths).clone()
            expected = [t.clone() for t in edge]
            for skip in (True, False):
                for t, orig in zip(edge, before, strict=True):
                    t.copy_(orig)
                w.decode_slots = order
                w.skip_empty = skip
                w.reader.o.fill_(torch.nan)
                y = w.decode(q[order], k[order], v[order], lengths[order])
                torch.testing.assert_close(y, reference[order], rtol=0, atol=0)
                for t, target in zip(edge, expected, strict=True):
                    torch.testing.assert_close(t, target, rtol=0, atol=0)


@unittest.skipUnless(
    os.getenv("ACTIVE_SMOKE") == "1", "needs model and final measurements"
)
class Service(unittest.TestCase):
    def test_stream(self):
        from active_serve import ActiveQC7
        from snapshot import tokens_from_file

        app = ActiveQC7(Path(os.environ.get("OUT", ROOT)))
        prompts = tokens_from_file(
            Path(os.environ["DATA"]) / "wikitext-test.arrow",
            app.engine.tokenizer,
            24 * 8193,
        ).view(24, -1)[:, :8064]
        received = [[] for _ in range(24)]

        def collect(batch):
            for i, t in batch:
                received[i].append(t)

        result = app.generate(prompts, collect)
        self.assertEqual(received, result)
        self.assertTrue(all(len(row) == 128 for row in result))
