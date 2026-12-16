"""Check independent page arenas and fused output against a per-sequence oracle."""

import torch
from cache import Geometry, reference_output
from decode import _write
from depth import pack
from kernels import Reader
from scale import batch_pack


@torch.inference_mode()
def main():
    torch.manual_seed(5)
    device = "cuda"
    basis = torch.eye(128, device=device).repeat(8, 1, 1)
    geo = Geometry(
        basis[:, :, :64].contiguous(),
        basis[:, :64].contiguous(),
        torch.zeros(8, 128, device=device),
        basis,
        "test",
    )
    k, v = torch.randn(2, 2, 1536, 8, 128, device=device, dtype=torch.bfloat16)
    v[1].add_(3.0)
    q = torch.randn(2, 16, 128, device=device, dtype=k.dtype)
    lengths = torch.tensor([1491, 1507], device=device, dtype=torch.int32)
    for rank, budget in [(16, 0), (64, 4)]:
        c = batch_pack(k.clone(), v, geo, 16, rank)
        position = torch.tensor([1490], device=device, dtype=torch.int32)
        new_k, new_v = torch.randn(2, 2, 8, 128, device=device, dtype=k.dtype)
        _write[(2,)](new_k, new_v, c.k, c.payload, c.offsets, position, 6, True)
        k[:, 1490] = new_k
        v[:, 1490] = new_v
        for fused in (False, True):
            reader = Reader(c, q, lengths, budget, 0.0, mode="mass", fused=fused)
            reader.run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                reader.run()
            graph.replay()
            for i in range(2):
                single = pack(k[i], v[i], geo, 16, rank)
                ordinary = Reader(
                    single, q[i : i + 1], lengths[i : i + 1], budget, 0.0, mode="mass"
                )
                ordinary.run()
                oracle = reference_output(
                    single, q[i : i + 1], lengths[i : i + 1], ordinary.queue
                )
                torch.testing.assert_close(
                    reader.output[i : i + 1], oracle, atol=3e-5, rtol=3e-4
                )
                assert torch.equal(reader.queue[i * 16 : i * 16 + 16], ordinary.queue)
            print(rank, budget, fused, "passed")


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
