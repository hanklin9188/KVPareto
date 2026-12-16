"""Compare replay to BF16-expanded groups, including shuffled slots and decode writes."""

import json
import os
from pathlib import Path

import torch

from hash_groups import aggregate, geometry, labels_for, take
from selective_kernel import GroupedWindow


@torch.inference_mode()
def test():
    torch.manual_seed(107)
    plans = json.loads(
        (
            Path(
                os.environ.get(
                    "SELECTIVE_STUDY", Path(__file__).parent / "results/selective"
                )
            )
            / "plans.json"
        ).read_text()
    )["plans"]
    layouts = sorted({tuple(x) for p in plans.values() for x in p if x[0] < 256})

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    g = geometry(rand(256, 8, 128), rand(128, 16, 128), 812)
    slots = torch.tensor([1, 0], device="cuda")
    cu = torch.tensor([0, 8064, 16128], device="cuda", dtype=torch.int32)
    lens = torch.zeros(2, device="cuda", dtype=torch.int32)
    q = rand(2, 16, 128)
    k, v = rand(2, 8, 128), rand(2, 8, 128)
    for layout in layouts:
        n, kb, vb, d = layout
        window = GroupedWindow(slots, layout, g)
        lens.zero_()
        window.decode(q, k, v, lens)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = window.decode(q, k, v, lens)
        x, y = rand(2, 8064, 8, 128), rand(2, 8064, 8, 128)
        window.seal(x.flatten(0, 1), y.flatten(0, 1), cu, None)
        stop = (31 - d) * 256
        a, b = [
            t[:, 256:stop].permute(2, 0, 1, 3).reshape(8, -1, 256, 128).float()
            for t in (x, y)
        ]
        labels = labels_for(a, b, g, "guided", n)
        ck, cv, count, _ = aggregate(a, b, labels, n, kb, vb)
        assert (count[..., : 256 - n] == 2).all() and (count[..., 256 - n :] == 1).all()
        for src, c in [(x, ck), (y, cv)]:
            src[:, 256:stop] = (
                take(c, labels).reshape(8, 2, -1, 128).permute(1, 2, 0, 3)
            )
        errors = []
        for j in range(128):
            lens.fill_(8065 + j)
            k.normal_()
            v.normal_()
            graph.replay()
            x = torch.cat((x, k[slots, None]), dim=1)
            y = torch.cat((y, v[slots, None]), dim=1)
            if j in (0, 63, 127):
                keys, values = [t[slots].transpose(1, 2).float() for t in (x, y)]
                attn = (
                    (q.view(2, 8, 2, 128).float() @ keys.transpose(-1, -2)) / 128**0.5
                ).softmax(-1)
                ref = (attn @ values).view_as(out)
                torch.testing.assert_close(out.float(), ref, rtol=0.025, atol=0.001)
                errors.append((out.float() - ref).abs().max().item())
        print(layout, max(errors), flush=True)
        del graph


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        test()
