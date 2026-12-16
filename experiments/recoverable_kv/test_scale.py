"""Check Llama packed attention against an independent quantize + dense reference."""

import unittest
from types import SimpleNamespace

import torch
from nanovllm.recoverable.stream import StreamWindow

from scale_report import trial


class Audit(unittest.TestCase):
    def test_open_loop(self):
        rows = [[0, 2, 2], [0.1, 2, 2], [0.2, 2, 2]]
        raw = {
            "times": [[0.1, 0.15], [0.13, 0.27], [0.23, 0.3]],
            "sent": [0.05, 0.11, 0.21],
            "seconds": 0.3,
        }
        result = trial(raw, rows)
        self.assertEqual(result["refills"], 1)
        self.assertAlmostEqual(result["tps"], 20)
        self.assertAlmostEqual(result["ttft95_ms"], 93)
        raw["times"][0].pop()
        with self.assertRaises(AssertionError):
            trial(raw, rows)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.inference_mode()
    def test_llama_pages(self):
        torch.manual_seed(0)
        hf = SimpleNamespace(
            num_key_value_heads=8, num_attention_heads=24, head_dim=128
        )
        cfg = SimpleNamespace(max_model_len=8192, max_num_seqs=2, hf_config=hf)
        w = StreamWindow(cfg, torch.arange(2, device="cuda"), 8, 8)
        w.reader.direct = w.reader.linear = True
        q = torch.randn(2, 24, 128, dtype=torch.bfloat16, device="cuda")
        k, v = torch.randn(2, 8192, 8, 128, dtype=torch.bfloat16, device="cuda")

        def quant(x, dim):
            x = x.view(-1, 256, 8, 128).float()
            scale = x.abs().amax(dim, keepdim=True) / 127
            return (
                ((x / scale + 0.5).floor().clamp(-127, 127) * scale)
                .bfloat16()
                .flatten(0, 1)
            )

        def integer(*xs):
            return torch.tensor(xs, dtype=torch.int32, device="cuda")

        for n in (127, 256, 512, 641, 8191):
            stop = max(256, n // 256 * 256)

            def restore(t, dim, stop=stop, n=n):
                if stop <= 256:
                    return t[: n + 1]
                return torch.cat((t[:256], quant(t[256:stop], dim), t[stop : n + 1]))

            keys, values = [
                restore(t, d).repeat_interleave(3, 1).float()
                for t, d in [(k, 1), (v, 3)]
            ]
            scores = torch.einsum("hd,thd->ht", q[0].float(), keys) / (128**0.5)
            ref = torch.einsum("ht,thd->hd", scores.softmax(1), values)
            for skip in (True, False):
                w.skip_empty = skip
                w.seal(k[:n], v[:n], integer(0, n), None)
                out = w.decode(
                    q,
                    k[n : n + 1].expand(2, -1, -1),
                    v[n : n + 1].expand(2, -1, -1),
                    integer(n + 1, 0),
                )
                torch.testing.assert_close(out[0].float(), ref, rtol=0.015, atol=0.003)
                self.assertTrue((out[1] == 0).all())


if __name__ == "__main__":
    unittest.main()
