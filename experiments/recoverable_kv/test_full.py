"""Check native attention against independent quantization across ring wraps."""

from types import SimpleNamespace

import torch
from nanovllm.recoverable.stream import StreamWindow

from corpus_eval import encode


@torch.inference_mode()
def check(kb, vb, delay, h=8, d=128, group=2):
    n = 256 * 10
    cfg = SimpleNamespace(max_num_seqs=2, max_model_len=n)
    cfg.hf_config = SimpleNamespace(
        num_key_value_heads=h, head_dim=d, num_attention_heads=h * group
    )
    slots = torch.tensor([1, 0], device="cuda")
    w = StreamWindow(cfg, slots, kb, vb, delay)
    k, v = torch.randn(2, 2, n, h, d, device="cuda", dtype=torch.bfloat16)
    v[:, 300, 1] = 0
    q = torch.randn(2, h * group, d, device="cuda", dtype=k.dtype)
    lengths = torch.zeros(2, device="cuda", dtype=torch.int32)
    kin, vin = torch.zeros_like(k[:, 0]), torch.zeros_like(v[:, 0])
    w.decode(q, kin, vin, lengths)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = w.decode(q, kin, vin, lengths)
    for starts in [(1536, 1280), (256, 512), (2304, 2048)]:
        a, b = starts
        cu = torch.tensor([0, b, a + b], device="cuda", dtype=torch.int32)
        w.seal(*(torch.cat([x[1, :b], x[0, :a]]) for x in (k, v)), cu, None)
        for step in range(256):
            for i, start in enumerate(starts):
                kin[i].copy_(k[i, start + step])
                vin[i].copy_(v[i, start + step])
            lengths.copy_(
                torch.tensor(starts, device="cuda", dtype=torch.int32) + step + 1
            )
            graph.replay()
            if step not in (0, 1, 255):
                continue
            for i, start in enumerate(starts):
                end = start + step + 1
                keys, values = [x[i, :end].clone() for x in (k, v)]
                stop = start - delay * 256
                if stop > 256:
                    pages = [
                        x[256:stop].view(-1, 256, h, d).permute(2, 0, 1, 3)
                        for x in (keys, values)
                    ]
                    ck, cv = encode(*pages, kb, vb)
                    for page, data in zip(pages, (ck, cv), strict=True):
                        page.copy_(data)
                scores = (keys.float().repeat_interleave(group, 1) * q[i].float()).sum(
                    -1
                ) / d**0.5
                expected = (
                    scores.softmax(0)[:, :, None]
                    * values.float().repeat_interleave(group, 1)
                ).sum(0)
                torch.testing.assert_close(
                    output[i].float(), expected, atol=0.004, rtol=0.025
                )
    print(h, d, group, kb, vb, delay, "passed", flush=True)


if __name__ == "__main__":
    torch.manual_seed(99)
    with torch.cuda.stream(torch.cuda.Stream()):
        for h, d, g in [(8, 128, 2), (8, 64, 4), (5, 64, 3), (8, 128, 3)]:
            for kb in (16, 8, 4):
                for vb in (4, 8, 16):
                    check(kb, vb, 0, h, d, g)
                check(kb, 4, 3, h, d, g)
