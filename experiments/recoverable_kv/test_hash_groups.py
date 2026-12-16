import unittest

import torch

from hash_groups import (
    METHODS,
    SIZES,
    aggregate,
    attention,
    gated_pairs,
    geometry,
    labels_for,
    pack,
    take,
    unpack,
)


class TestHash(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.q = torch.randn(12, 4, 16)
        self.k = torch.randn(2, 2, 256, 16)
        self.v = torch.randn_like(self.k)
        self.g = geometry(self.k[:, 0].transpose(0, 1), self.q, 23)

    def test_geometry(self):
        delta = self.k[:, 0, 0] - self.k[:, 0, 1]
        actual = (delta[:, None] @ self.g["f"]).square().sum((-1, -2))
        queries = self.q.reshape(12, 2, 2, 16)
        expected = (queries * delta[None, :, None]).sum(-1).square().mean((0, 2)) / 16
        torch.testing.assert_close(actual, expected)

    def test_partition(self):
        for name in METHODS:
            for n in SIZES:
                labels = labels_for(self.k, self.v, self.g, name, n)
                a, b, c, size = aggregate(self.k, self.v, labels, n, 16, 16)
                self.assertTrue((c > 0).all(), (name, n))
                self.assertTrue((c.sum(-1) == 256).all())
                self.assertEqual(size, 2 * 2 * n * (16 * 4 + 1))
                self.assertEqual(a.shape, b.shape)

    def test_count(self):
        labels = labels_for(self.k, self.v, self.g, "guided", 192)
        k, v, count, _ = aggregate(self.k, self.v, labels, 192, 16, 16)
        q = self.k[:, :, :4]
        compact = attention(q, k, v, count)
        expanded = attention(q, take(k, labels), take(v, labels), None)
        torch.testing.assert_close(compact, expanded, atol=1e-6, rtol=1e-5)
        # Equal keys and arbitrary values preserve the original attention output.
        same = torch.ones_like(self.k)
        a, b, c, _ = aggregate(same, self.v, labels, 192, 16, 16)
        torch.testing.assert_close(
            attention(q, a, b, c),
            attention(q, same, self.v, None),
            atol=6e-4,
            rtol=1e-3,
        )

    def test_rejection(self):
        k, v, size = gated_pairs(self.k, self.v, self.g, 0)
        self.assertTrue(torch.equal(k, self.k.bfloat16()))
        self.assertTrue(torch.equal(v, self.v.bfloat16()))
        self.assertEqual(size, 4 * 256 * 65 + 5 * 4)
        _, _, half = gated_pairs(self.k, self.v, self.g, float("inf"))
        self.assertEqual(half, 4 * 128 * 65 + 5 * 4)

    def test_nibbles(self):
        for bits in (4, 8, 16):
            for axis in (-1, -2):
                x = self.k.bfloat16().float()
                a, s = pack(x, bits, axis)
                self.assertEqual(a.nbytes, x.numel() * bits // 8)
                y = unpack((a, s), bits)
                if bits == 16:
                    self.assertTrue(torch.equal(x, y.float()))
                else:
                    ref = ((x / s + 0.5).floor() * s).bfloat16()
                    torch.testing.assert_close(y, ref)


if __name__ == "__main__":
    unittest.main()
