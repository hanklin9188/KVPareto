"""Check native attention against independent quantization across ring wraps."""

from types import SimpleNamespace

import torch
from corpus_eval import encode

from nanovllm.recoverable.stream import StreamWindow


@torch.inference_mode()
def check(kb, vb, delay):
    n = 256 * 10
    cfg = SimpleNamespace(max_num_seqs=2, max_model_len=n, metric_bits=16)
    slots = torch.tensor([1, 0], device="cuda")
    w = StreamWindow(cfg, {}, {}, 7, slots, kb, vb, delay)
    k, v = torch.randn(2, 2, n, 8, 128, device="cuda", dtype=torch.bfloat16)
    v[:, 300, 1] = 0
    q = torch.randn(2, 16, 128, device="cuda", dtype=k.dtype)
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
                        x[256:stop].view(-1, 256, 8, 128).permute(2, 0, 1, 3)
                        for x in (keys, values)
                    ]
                    ck, cv = encode(*pages, {}, 128, kb, vb)
                    for page, data in zip(pages, (ck, cv), strict=True):
                        page.copy_(data)
                scores = (keys.float().repeat_interleave(2, 1) * q[i].float()).sum(
                    -1
                ) / 128**0.5
                expected = (
                    scores.softmax(0)[:, :, None]
                    * values.float().repeat_interleave(2, 1)
                ).sum(0)
                torch.testing.assert_close(
                    output[i].float(), expected, atol=0.004, rtol=0.025
                )
    print(kb, vb, delay, "passed", flush=True)


if __name__ == "__main__":
    torch.manual_seed(99)
    with torch.cuda.stream(torch.cuda.Stream()):
        for kb in (16, 8, 4):
            for vb in (4, 8, 16):
                check(kb, vb, 0)
            check(kb, 4, 3)
