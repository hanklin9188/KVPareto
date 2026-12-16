"""At each boundary compare append and seal against a fresh full prefill."""

import unittest
from types import SimpleNamespace

import torch
from nanovllm.recoverable.grouped import FusedWindow
from nanovllm.recoverable.stream import StreamWindow


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Live(unittest.TestCase):
    @torch.inference_mode()
    def test_rollover(self):
        torch.manual_seed(21)

        def rand(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

        def ints(*v):
            return torch.tensor(v, device="cuda", dtype=torch.int32)

        cfg = SimpleNamespace(max_num_seqs=2, max_model_len=8192)
        slots = torch.arange(2, device="cuda")
        sketch = {"query_hash": rand(8, 128, 16)}
        x, y = rand(8192, 8, 128), rand(8192, 8, 128)
        q = rand(2, 16, 128)
        for layout in (None, [192, 8, 8, 0], [128, 8, 4, 3]):

            def make(layout=layout):
                if layout:
                    return FusedWindow(slots, layout, sketch)
                return StreamWindow(cfg, slots, 8, 8)

            w, ref = make(), make()
            w.skip_empty = True
            if layout:
                w.rolling = True
            else:
                w.reader.direct = w.reader.linear = True
            for pos in (
                1,
                254,
                255,
                256,
                511,
                512,
                768,
                1024,
                1280,
                1536,
                4096,
                7936,
                8191,
            ):
                w.seal(x[:pos], y[:pos], ints(0, pos), None)
                ref.seal(x[: pos + 1], y[: pos + 1], ints(0, pos + 1), None)
                args = (
                    q,
                    x[pos : pos + 1].expand(2, -1, -1),
                    y[pos : pos + 1].expand(2, -1, -1),
                    ints(pos + 1, 0),
                )
                actual = w.decode(*args)
                if layout:
                    expected = ref.decode(*args)
                else:
                    ref.reader.q = q
                    ref.reader.lengths = args[-1]
                    expected = ref.reader.run().to(q.dtype)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
