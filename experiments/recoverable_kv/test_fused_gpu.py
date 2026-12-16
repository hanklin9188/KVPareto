"""Independent PyTorch page grouping, quantization and expanded attention oracle."""

import torch

from fused_calibrate import expanded
from fused_page import FusedWindow
from fused_reference import reference
from hash_groups import pack, unpack


@torch.inference_mode()
def test():
    torch.manual_seed(549)
    device = "cuda"

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    # Exact projections and squared differences avoid ambiguous floating-point ties.
    r = (
        torch.eye(128, 16, device=device, dtype=torch.bfloat16)
        .expand(8, -1, -1)
        .contiguous()
    )
    g = {"query_hash": r}
    b = 2
    slots = torch.tensor([1, 0], device=device)
    x, y = [rand(b, 8064, 8, 128).round_() for _ in range(2)]
    x[:, 256:512] = 0
    y[:, 256:512] = 0
    cu = torch.tensor([0, 8064, 16128], device=device, dtype=torch.int32)
    q = rand(b, 16, 128)
    dk, dv = rand(b, 8, 128), rand(b, 8, 128)
    lens = torch.full((b,), 8065, device=device, dtype=torch.int32)
    for n in (224, 192, 128, 64, 32):
        for kb, vb in ((16, 16), (8, 8), (4, 8), (8, 4), (4, 4)):
            w = FusedWindow(slots, [n, kb, vb, 0], g)
            w.seal(x.flatten(0, 1), y.flatten(0, 1), cu, None)
            a, c = reference(
                x[0, 256:1024].view(3, 256, 8, 128).transpose(1, 2).transpose(0, 1),
                y[0, 256:1024].view(3, 256, 8, 128).transpose(1, 2).transpose(0, 1),
                r[:, None],
                n,
            )
            for val, bits, axis, code, scale in [
                (a, kb, -2, w.k, w.ks),
                (c, vb, -1, w.v, w.vs),
            ]:
                ref = unpack(pack(val, bits, axis), bits)
                s = None if scale is None else scale[1, :, :3].unsqueeze(axis)
                got = unpack((code[1, :, :3], s), bits)
                torch.testing.assert_close(got, ref, atol=0.01, rtol=0.01)
            w.decode(q, dk, dv, lens)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = w.decode(q, dk, dv, lens)
            dk.normal_()
            dv.normal_()
            graph.replay()
            full = [
                torch.cat([t[slots, :256], h, t[slots, 7936:], last[:, None]], 1)
                .transpose(1, 2)
                .float()
                for t, h, last in zip((x, y), expanded(w), (dk, dv), strict=True)
            ]
            attn = (
                q.view(b, 8, 2, 128).float() @ full[0].transpose(-2, -1) / 128**0.5
            ).softmax(-1)
            ref = (attn @ full[1]).reshape_as(out)
            torch.testing.assert_close(out.float(), ref, atol=0.001, rtol=0.025)
            print(n, kb, vb, (out.float() - ref).abs().max().item(), flush=True)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        test()
