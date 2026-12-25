"""E4M3 tensorwise native GEMM and explicitly resident phase policies."""

import gc

import torch
import triton
import triton.language as tl
from nanovllm.utils.context import get_context
from torch import nn

from compression.weights import Lookup, Packed


@triton.jit
def _amax(X, Partial, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(X + i, i < N, 0.0).to(tl.float32)
    tl.store(Partial + tl.program_id(0), tl.max(tl.abs(v), 0))


@triton.jit
def _cast(X, Y, S, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(X + i, i < N, 0.0).to(tl.float32)
    tl.store(Y + i, tl.clamp(v / tl.load(S), -448.0, 448.0), i < N)


def encode(x):
    x = x.contiguous()
    count = x.numel()
    partial = torch.empty(
        triton.cdiv(count, 4096), device=x.device, dtype=torch.float32
    )
    _amax[(partial.numel(),)](x, partial, count, 4096)
    s = partial.amax().clamp_min_(1e-12).div_(448.0)
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    _cast[(triton.cdiv(count, 1024),)](x, y, s, count, 1024)
    return y, s


class FP8(nn.Module):
    def __init__(self, w):
        super().__init__()
        if w.dtype != torch.bfloat16 or not w.is_cuda or any(d % 16 for d in w.shape):
            raise ValueError("Requires aligned CUDA BF16 weights")
        q, s = encode(w.detach())
        self.register_buffer("q", q)
        self.register_buffer("scale", s)

    def forward(self, x):
        q, s = encode(x)
        return torch._scaled_mm(
            q,
            self.q.T,
            scale_a=s,
            scale_b=self.scale,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
        )


class Switch(nn.Module):
    def __init__(self, prefill, decode):
        super().__init__()
        self.prefill = prefill
        self.decode = decode

    def forward(self, x):
        return (self.prefill if get_context().is_prefill else self.decode)(x)


def convert(layer, mode):
    if mode == "bf16":
        return layer
    if layer.bias is not None:
        raise ValueError("Expected bias-free linear")
    w = layer.weight
    if mode == "fp8":
        return FP8(w)
    if mode == "int8":
        return Packed(w, 8)
    if mode in ("fp8-int8", "bf16-int8"):
        return Switch(FP8(w) if mode == "fp8-int8" else layer, Packed(w, 8))
    raise ValueError(mode)


@torch.no_grad()
def transform(model, plan):
    if len(model.model.layers) != 28:
        raise ValueError("Llama 3.2-3B only")
    if "layout" in plan:
        model.research_kv_layout = plan["layout"]
    for i, l in enumerate(model.model.layers):
        for name, module, attrs in [
            ("mlp", l.mlp, ("gate_up_proj", "down_proj")),
            ("attn", l.self_attn, ("qkv_proj", "o_proj")),
        ]:
            mode = plan.get(name, "bf16")
            if isinstance(mode, list):
                mode = mode[i]
            for attr in attrs:
                setattr(module, attr, convert(getattr(module, attr), mode))
        if i % 3 == 2:
            gc.collect()
    if plan.get("head"):
        assert (
            model.lm_head.weight.data_ptr()
            == model.model.embed_tokens.weight.data_ptr()
        )
        model.lm_head = Packed(model.lm_head.weight, 8, True)
        model.model.embed_tokens = Lookup(model.lm_head)
    gc.collect()
    allocations = {
        v.untyped_storage().data_ptr(): v.untyped_storage().nbytes()
        for v in [*model.parameters(), *model.buffers()]
    }
    return {"model_mib": sum(allocations.values()) / 2**20}
