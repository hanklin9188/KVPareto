"""Check packed readers and fused prefill against a separate PyTorch implementation."""

from types import SimpleNamespace

import torch
from nanovllm.layers.rotary_embedding import RotaryEmbedding, apply_rotary_emb
from nanovllm.recoverable.kernels import _mma_base
from nanovllm.recoverable.stream import StreamWindow


def project(x, y, mode):
    if mode == 2:
        s = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-20)
        return ((x / s + 0.5).floor().clamp(-127, 127) @ y.float()) * s
    return x.bfloat16().float() @ y.bfloat16().float()


def reference(q, k, v, c, mode):
    # One request, first KV head. Merge partial softmax using page maxima.
    partial = []
    for p in range(4):
        start = p * 256
        middle = p in (1, 2)
        if middle:
            kc = c.key_codes[0, 0, p - 1]
            ks = c.key_scales[0, 0, p - 1]
            scores = project(q.float() * ks, kc.T, mode)
        else:
            scores = q.float() @ k[start : start + 256, 0].float().T
        scores = scores / 128**0.5
        m = scores.amax(1, keepdim=True)
        w = (scores - m).exp()
        if middle:
            out = project(w * c.scales[0, 0, p - 1], c.codes[0, 0, p - 1], mode)
        else:
            out = w.bfloat16().float() @ v[start : start + 256, 0].float()
        partial.append((m, w.sum(1, keepdim=True), out))
    m, l, o = [torch.stack(items) for items in zip(*partial, strict=True)]
    f = (m - m.amax(0)).exp()
    return (o * f).sum(0) / (l * f).sum(0)


@torch.inference_mode()
def main():
    torch.manual_seed(991)
    cfg = SimpleNamespace(max_num_seqs=1, max_model_len=1024)
    slot = torch.zeros(1, device="cuda", dtype=torch.long)
    window = StreamWindow(cfg, slot, 8, 8)
    rope = RotaryEmbedding(128, 128, 1024, 10000).cuda().cos_sin_cache
    for n in (896, 897, 1024):
        k, v = torch.randn(2, n, 8, 128, device="cuda", dtype=torch.bfloat16)
        pos = torch.arange(n, device="cuda")
        expect = apply_rotary_emb(k, *rope[:n].chunk(2, -1))
        cu = torch.tensor([0, n], device="cuda", dtype=torch.int32)
        window.seal(k, v, cu, None, rope, pos)
        torch.testing.assert_close(k.float(), expect.float(), atol=0.016, rtol=0.008)
        print("rope", n, (k - expect).abs().max().item(), flush=True)
    r = window.reader
    r.q.normal_()
    for mode in (1, 2):
        r.compute_mode = mode
        out = r.run()
        expected = reference(r.q[0, :2], k, v, r.cache, mode)
        torch.testing.assert_close(out[0, :2], expected, atol=0.0002, rtol=0.005)
        print("mode", mode, (out[0, :2] - expected).abs().max().item(), flush=True)
    asm = [
        line.strip().split()[0]
        for compiled in _mma_base.device_caches[0][0].values()
        for line in compiled.asm["ptx"].splitlines()
        if "mma.sync" in line and ".s8" in line
    ]
    assert asm
    print("INT8", asm[0], len(asm))


if __name__ == "__main__":
    main()
