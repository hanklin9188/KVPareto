"""Test all three GQA query rows, grouped mass and BF16 rolling edges."""

import hashlib
import json
import unittest
from pathlib import Path

import torch
from nanovllm.recoverable import serving
from nanovllm.recoverable.grouped import FusedWindow

from fused_calibrate import expanded


class LlamaQC(unittest.TestCase):
    def setUp(self):
        root = Path(serving.__file__).parent
        manifest = json.loads((root / "llama_qc7.json").read_text())
        self.layers = manifest["layers"]
        raw = (root / "llama_qc7.bf16").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), manifest["sha256"])
        self.g = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(
            -1, 8, 128, 16
        )
        self.assertEqual(len(self.layers), len(self.g))

    def test_asset(self):
        self.assertTrue(self.g.isfinite().all())
        self.assertTrue(0 < len(self.layers) < 28)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.inference_mode()
    def test_grouped(self):
        torch.manual_seed(42)

        def rand(*s):
            return torch.randn(*s, dtype=torch.bfloat16, device="cuda")

        def ints(*s):
            return torch.tensor(s, device="cuda", dtype=torch.int32)

        x, y = rand(2, 8192, 8, 128)
        q = rand(2, 24, 128)
        for layout in sorted(set(map(tuple, self.layers.values()))):
            w = FusedWindow(
                torch.arange(2, device="cuda"),
                layout,
                {"query_hash": self.g[0]},
                group=3,
            )
            w.rolling = w.skip_empty = True
            for pos in (511, 512, 1280, 8064, 8191):
                w.seal(x[:pos], y[:pos], ints(0, pos), None)
                out = w.decode(
                    q,
                    x[pos : pos + 1].expand(2, -1, -1),
                    y[pos : pos + 1].expand(2, -1, -1),
                    ints(pos + 1, 0),
                )
                self.assertTrue((out[1] == 0).all())
                stop = max(256, (pos // 256 - layout[-1]) * 256)
                k, v = [
                    torch.cat((t[:256], m[0, : stop - 256], t[stop : pos + 1]))
                    .transpose(0, 1)
                    .float()
                    for t, m in zip((x, y), expanded(w), strict=True)
                ]
                attn = (
                    q[0].float().view(8, 3, 128) @ k.transpose(1, 2) / 128**0.5
                ).softmax(-1)
                torch.testing.assert_close(
                    out[0].float(), (attn @ v).reshape(24, 128), atol=0.002, rtol=0.025
                )


if __name__ == "__main__":
    unittest.main()
