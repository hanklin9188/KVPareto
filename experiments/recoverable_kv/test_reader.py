"""GPU correctness checks: GQA, partial pages, budget, graph replay, and bounds."""
import json

import torch

from cache import Geometry, pack_cache, reference_output
from kernels import Reader


@torch.no_grad()
def main():
    torch.manual_seed(7)
    device, n, hk, hq, d = "cuda", 299, 2, 4, 128
    eye = torch.eye(d, device=device)
    geometry = Geometry(eye[:, :64].repeat(hk, 1, 1).contiguous(),
                        eye[:64].repeat(hk, 1, 1).contiguous(),
                        torch.zeros(hk, d, device=device), eye.repeat(hk, 1, 1), "test")
    k = torch.randn(n, hk, d, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    v[:128, :, 8:] = 0
    v[128:256, :, 24:] = 0
    v[128:256, 1, 24:50] = torch.randn(128, 26, device=device, dtype=v.dtype)
    q = torch.randn(3, hq, d, device=device, dtype=torch.bfloat16)
    lengths = torch.tensor([1, 129, n], device=device, dtype=torch.int32)
    cache = pack_cache(k, v, geometry, distortion=0.01)
    assert set(cache.ranks.tolist()) == {0, 16, 32, 64}, cache.ranks
    dense = pack_cache(k, v, geometry, force_rank=0)
    original = reference_output(dense, q, lengths)
    measurements = []
    for budget in (0, 1, 2):
        reader = Reader(cache, q.clone(), lengths.clone(), budget=budget, tolerance=0.)
        actual = reader.run().clone()
        expected = reference_output(cache, q, lengths, reader.queue)
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)
        error = (actual - original).norm(dim=-1).flatten()
        assert bool((error <= reader.bounds + 5e-5).all()), (error, reader.bounds)
        assert bool((reader.counts <= budget).all())
        if budget:
            for row in reader.queue.tolist():
                selected = [x for x in row if x >= 0]
                assert len(set(selected)) == len(selected)
        # Capture once, then change query, lengths, and tolerance without recapture.
        for _ in range(3):
            reader.run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            reader.run()
        reader.q.mul_(0.5)
        reader.lengths.fill_(n)
        reader.tolerance.fill_(1e6)
        graph.replay()
        expected = reference_output(cache, reader.q, reader.lengths)
        torch.testing.assert_close(reader.output, expected, atol=3e-5, rtol=3e-4)
        assert reader.counts.sum().item() == 0
        reader.tolerance.zero_()
        graph.replay()
        expected = reference_output(cache, reader.q, reader.lengths, reader.queue)
        torch.testing.assert_close(reader.output, expected, atol=3e-5, rtol=3e-4)
        if budget:
            assert reader.counts.sum().item() > 0
        measurements.append({"budget": budget, "max_oracle_error": (reader.output - expected).abs().max().item(),
                             "graph_routing_changed_without_recapture": True})
    # Exact pages exercise the no-compression fallback.
    reader = Reader(dense, q, lengths, budget=0)
    torch.testing.assert_close(reader.run(), original, atol=3e-5, rtol=3e-4)
    for _ in range(3):
        reader.run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        reader.run()
    pointers = (dense.payload.data_ptr(), dense.ranks.data_ptr(), dense.offsets.data_ptr())
    # Reformat an already allocated dense page in place. No new graph/buffers.
    # Space reclamation/append allocation is outside this reader-only test.
    offset = int(dense.offsets[2])
    values = v[256:, 0].float()
    codes = torch.zeros(128, 16, device=device, dtype=v.dtype)
    codes[:len(values)] = (values - dense.mean[0, 2])[:, :16].to(v.dtype)
    dense.payload[offset:offset + codes.numel()].copy_(codes.flatten())
    dense.ranks[2] = 16
    reconstruction = codes[:len(values)].float() @ dense.decoder[0, :16] + dense.mean[0, 2]
    dense.errors[2] = dense.fine_errors[2] = (values - reconstruction).norm(dim=-1).max() * 1.0001
    graph.replay()
    torch.testing.assert_close(reader.output, reference_output(dense, q, lengths), atol=3e-5, rtol=3e-4)
    assert not torch.allclose(reader.output, original, atol=1e-4)
    assert pointers == (dense.payload.data_ptr(), dense.ranks.data_ptr(), dense.offsets.data_ptr())
    measurements.append({"page_codec_changed_after_capture": True, "buffer_addresses_unchanged": True})
    print(json.dumps({"passed": True, "tests": measurements, "memory": cache.memory()}, indent=2))


if __name__ == "__main__":
    main()
