"""Exercise actual serving arena refills, strided append, graph replay and MMA."""

from types import SimpleNamespace

import torch
from cache import Geometry, reference_output
from depth import pack
from unified import check_queue

from nanovllm.recoverable.serving import Window


@torch.inference_mode()
def main():
    torch.manual_seed(5)

    def random(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    cfg = SimpleNamespace(max_num_seqs=2, max_model_len=1536, metric_mma=True)
    eye = torch.eye(128, device="cuda")
    basis = eye.repeat(8, 1, 1)
    geo = Geometry(
        basis[:, :, :64].contiguous(),
        basis[:, :64].contiguous(),
        basis[:, 0],
        basis,
        "test",
    )
    head = {
        "weight": random(32, 128).float(),
        "basis": eye[:, 16:48].contiguous(),
        "eps": 0.001,
    }
    for idx, r, rank in [(1, 16, 16), (2, 32, 32), (4, 16, 64)]:
        window = Window(cfg, vars(geo), head, idx)
        reader = window.reader
        q = random(2, 16, 128)
        k, v = random(2, 16, 128).chunk(2, dim=1)
        lengths = torch.full((2,), 1491, device="cuda", dtype=torch.int32)
        window.decode(q, k, v, lengths)
        ptx = reader.compiled.asm["ptx"]
        assert "mma.sync" in ptx and ".bf16.bf16." in ptx
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = window.decode(q, k, v, lengths)
        for pos in [1490, 1535]:
            keys, values = random(2, 2, 1536, 8, 128)
            window.prefill(
                keys[:, :pos].reshape(-1, 8, 128), values[:, :pos].reshape(-1, 8, 128)
            )
            lengths.fill_(pos + 1)
            q.normal_()
            k.normal_()
            v.normal_()
            keys[:, pos] = k
            values[:, pos] = v
            graph.replay()
            if reader.budget:
                check_queue(reader)
            for i in range(2):
                cache = pack(keys[i], values[i], geo, r, rank)
                oracle = reference_output(
                    cache,
                    q[i : i + 1],
                    lengths[i : i + 1],
                    reader.queue[i * 16 : i * 16 + 16],
                )
                torch.testing.assert_close(
                    output[i : i + 1].float(), oracle, atol=0.002, rtol=0.02
                )
            print("passed", r, rank, pos, "BF16 MMA")


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
