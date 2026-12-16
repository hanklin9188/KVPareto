"""Packed-code oracle and graph rollover for mixed lengths and stable slots."""

from types import SimpleNamespace

import torch
from unified import check_queue

from nanovllm.recoverable.stream import StreamWindow
from nanovllm.utils.context import reset_context, set_context


def unpack(x, bits):
    if bits == 4:
        x = torch.stack([x & 15, x >> 4], -1).flatten(-2).int()
        x = (x ^ 8) - 8
    return x.float()


@torch.inference_mode()
def check(bits, opt, key_bits=16):
    cfg = SimpleNamespace(max_num_seqs=2, max_model_len=1024, metric_bits=bits)
    eye = torch.eye(128, device="cuda")
    basis = eye.repeat(8, 1, 1)
    geo = {"encoder": basis[:, :, :64], "decoder": basis[:, :64]}
    head = {
        "basis": eye[:, 16:48],
        "eps": 0.001,
        "weight": torch.randn(32, 128, device="cuda"),
    }
    slots = torch.tensor([1, 0], device="cuda")
    w = StreamWindow(cfg, geo, head, opt, slots, key_bits)
    reader = w.reader
    c = reader.cache
    rank = c.max_rank
    k, v = torch.randn(2, 2, 1024, 8, 128, device="cuda", dtype=torch.bfloat16)
    v[0, :, 0, 0] = 0
    # The first input row gets slot 1 with one sealed middle page.
    set_context(
        True,
        cu_seqlens_q=torch.tensor([0, 768, 1280], device="cuda", dtype=torch.int32),
    )
    w.prefill(*(torch.cat((x[1, :768], x[0, :512])) for x in (k, v)))
    reset_context()
    q = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16)
    lengths = torch.zeros(2, device="cuda", dtype=torch.int32)
    kin, vin = torch.zeros_like(k[:, 0]), torch.zeros_like(v[:, 0])
    w.decode(q, kin, vin, lengths)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = w.decode(q, kin, vin, lengths)
    for j in range(2):
        pos = [512 + j, 768 + j]
        for i, p in enumerate(pos):
            kin[i].copy_(k[i, p])
            vin[i].copy_(v[i, p])
        lengths.copy_(torch.tensor(pos, device="cuda", dtype=torch.int32) + 1)
        graph.replay()
        if reader.budget:
            check_queue(reader)
        for i, p in enumerate(pos):
            expected_keys = k[i, : p + 1].clone()
            if key_bits == 16:
                assert torch.equal(c.k[i].flatten(0, 1)[: p + 1], expected_keys)
            else:
                assert torch.equal(c.k[i, 0], expected_keys[:256])
                assert torch.equal(c.k[i, 1, : j + 1], expected_keys[p - j : p + 1])
            assert torch.equal(
                c.payload[i, :, 1, : j + 1], v[i, p - j : p + 1].transpose(0, 1)
            )
            assert torch.equal(c.payload[i, :, 0], v[i, :256].transpose(0, 1))
            values = v[i, : p + 1].repeat_interleave(2, 1).float()
            for page in range(1, p // 256):
                section = slice(page * 256, (page + 1) * 256)
                if key_bits < 16:
                    page_keys = k[i, section].transpose(0, 1).float()
                    limit = 2 ** (key_bits - 1) - 1
                    scale = (page_keys.abs().amax(1) / limit).clamp_min(1.0e-12)
                    torch.testing.assert_close(c.key_scales[i, :, page - 1], scale)
                    actual_k = unpack(c.key_codes[i, :, page - 1], key_bits)
                    torch.testing.assert_close(
                        actual_k,
                        (page_keys / scale[:, None] + 0.5).floor().clamp(-limit, limit),
                        rtol=0,
                        atol=1,
                    )
                    expected_keys[section] = (
                        (actual_k * scale[:, None]).transpose(0, 1).bfloat16()
                    )
                x = v[i, section].transpose(0, 1).float()
                mu = x.mean(1, keepdim=True)
                torch.testing.assert_close(c.mean[i, :, page], mu[:, 0])
                z = (x - mu).bfloat16().float()[:, :, :rank]
                actual = unpack(c.codes[i, :, page - 1], bits)
                if bits < 16:
                    limit = 2 ** (bits - 1) - 1
                    scale = (z.abs().amax(1) / limit).clamp_min(1.0e-12)
                    torch.testing.assert_close(c.scales[i, :, page - 1], scale)
                    expected = (z / scale[:, None] + 0.5).floor().clamp(-limit, limit)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=1)
                    actual = (actual * scale[:, None]).bfloat16().float()
                else:
                    torch.testing.assert_close(actual, z)
                chosen = (reader.queue[i * 16 : (i + 1) * 16] == page).any(1)
                decoded = mu.expand(-1, 256, -1).repeat_interleave(2, 0).clone()
                mask = (
                    torch.arange(rank, device="cuda")[None, :] < c.base_rank
                ) | chosen[:, None]
                decoded[:, :, :rank] += actual.repeat_interleave(2, 0) * mask[:, None]
                values[section] = decoded.transpose(0, 1)
            keys = expected_keys.repeat_interleave(2, 1).float()
            prob = ((keys * q[i].float()).sum(-1) / 128**0.5).softmax(0)
            oracle = (prob[:, :, None] * values).sum(0)
            torch.testing.assert_close(out[i].float(), oracle, atol=0.003, rtol=0.02)
    print(key_bits, bits, rank, "passed")


if __name__ == "__main__":
    torch.manual_seed(99)
    with torch.cuda.stream(torch.cuda.Stream()):
        for bits in (16, 8, 4):
            for opt in (1, 2, 4):
                check(bits, opt)
        for kb, vb in [(8, 4), (4, 8), (4, 16), (8, 8)]:
            for opt in (1, 2, 3, 4):
                check(vb, opt, kb)
