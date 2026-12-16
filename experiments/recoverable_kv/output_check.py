"""Check shared-prefix output against explicit per-scenario GQA attention."""

import torch

from output_probe import attention


@torch.inference_mode()
def check():
    torch.manual_seed(12)
    for heads, width, g in [(8, 128, 2), (8, 128, 3), (8, 64, 4), (5, 64, 3)]:

        def rand(n, h, width=width):
            return torch.randn(n, h, width, device="cuda", dtype=torch.bfloat16)

        for length in (31, 3968):
            pk, pv = rand(length, heads), rand(length, heads)
            q, k, v = rand(17, heads * g), rand(17, heads), rand(17, heads)
            # Stress the self-token merge with unusually high self logits.
            q[0] = k[0].repeat_interleave(g, 0)
            actual = attention(q, k, v, pk, pv)
            reference = []
            for i in range(len(q)):
                keys = torch.cat([pk, k[i : i + 1]]).float().repeat_interleave(g, 1)
                values = torch.cat([pv, v[i : i + 1]]).float().repeat_interleave(g, 1)
                scores = (keys * q[i].float()).sum(-1) * width**-0.5
                reference.append((scores.softmax(0)[..., None] * values).sum(0))
            expected = torch.stack(reference)
            torch.testing.assert_close(actual.float(), expected, atol=0.004, rtol=0.025)
            print(
                heads, width, g, length, (actual.float() - expected).abs().max().item()
            )


if __name__ == "__main__":
    check()
