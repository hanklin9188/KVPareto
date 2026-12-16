"""Compare identical sketch rules on exactly representable synthetic projections."""

import json
from statistics import median

import torch

from fused_page import FusedWindow
from fused_reference import reference
from hash_groups import pack


class Materialized(FusedWindow):
    def seal(self, k, v, cu, lengths):
        b = len(self.slots)
        inputs = []
        for x, edge in zip((k, v), self.edges, strict=True):
            x = x.view(b, -1, 8, 128)
            edge[:, :, 0].index_copy_(0, self.slots, x[:, :256].transpose(1, 2))
            edge[:, :, 1, :, :].narrow(2, 0, 128).index_copy_(
                0, self.slots, x[:, 7936:].transpose(1, 2)
            )
            inputs.append(
                x[:, 256:7936].permute(2, 0, 1, 3).reshape(8, b * 30, 256, 128).float()
            )
        groups = reference(*inputs, self.g["query_hash"][:, None], self.n)
        for x, bits, axis, code, scale in zip(
            groups,
            (self.kb, self.vb),
            (-2, -1),
            (self.k, self.v),
            (self.ks, self.vs),
            strict=True,
        ):
            y, s = pack(x, bits, axis)
            for src, dest in ((y, code), (s, scale)):
                dest.index_copy_(
                    0, self.slots, src.reshape(8, b, *dest.shape[2:]).transpose(0, 1)
                )


def measure(fn):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    events = []
    for _ in range(25):
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        fn()
        b.record()
        events.append((a, b))
    torch.cuda.synchronize()
    return {
        "ms": median(a.elapsed_time(b) for a, b in events),
        "extra_bytes": torch.cuda.max_memory_allocated() - before,
    }


@torch.inference_mode()
def main():
    torch.manual_seed(130)
    device = "cuda"
    k, v = [
        torch.randn(4 * 8064, 8, 128, device=device, dtype=torch.bfloat16).round_()
        for _ in range(2)
    ]
    r = (
        torch.eye(128, 16, device=device, dtype=torch.bfloat16)
        .expand(8, -1, -1)
        .contiguous()
    )
    slots = torch.arange(4, device=device)
    cu = torch.arange(5, device=device, dtype=torch.int32) * 8064
    results = []
    for n in (32, 128, 192, 224):
        a, b = [
            cls(slots, (n, 8, 8, 0), {"query_hash": r})
            for cls in (Materialized, FusedWindow)
        ]
        old = measure(lambda a=a: a.seal(k, v, cu, None))
        new = measure(lambda b=b: b.seal(k, v, cu, None))
        for p, q in zip(
            (a.k, a.v, a.ks, a.vs, *a.edges),
            (b.k, b.v, b.ks, b.vs, *b.edges),
            strict=True,
        ):
            torch.testing.assert_close(p, q)
        results.append({"groups": n, "materialized": old, "fused": new})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
