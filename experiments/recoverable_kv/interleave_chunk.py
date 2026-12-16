"""One contiguous BF16 prefix under construction, shared across requests in turn."""

import torch
from flash_attn import flash_attn_varlen_func
from nanovllm.utils.context import get_context

from interleave import P


class Prefix:
    def __init__(self, device):
        self.k, self.v = torch.empty(2, P, 8, 128, device=device, dtype=torch.bfloat16)
        self.end = 0

    def __call__(self, window, q, k, v, context):
        end = context.max_seqlen_k
        if len(context.cu_seqlens_q) != 2 or end != self.end + len(q) or end > P:
            raise ValueError("Expected contiguous QC7 chunks from one request")
        self.k[self.end : end].copy_(k)
        self.v[self.end : end].copy_(v)
        if end == P:
            # QC7 packs a complete history only. Reuse the same slots and
            # the same hash/quantization kernels as the unsplit baseline.
            window.seal(self.k, self.v, context.cu_seqlens_k, None)
        self.end = 0 if end == P else end
        return flash_attn_varlen_func(
            q,
            self.k[:end],
            self.v[:end],
            max_seqlen_q=len(q),
            cu_seqlens_q=context.cu_seqlens_q,
            max_seqlen_k=end,
            cu_seqlens_k=context.cu_seqlens_k,
            softmax_scale=128**-0.5,
            causal=True,
        )


def install(engine):
    r = engine.model_runner
    layers = [m for m in r.model.modules() if getattr(m, "window", None) is not None]
    if len(layers) != 28:
        raise ValueError("Expected Qwen3 0.6B QC7")
    for layer in layers:
        if hasattr(layer, "prefix_stage"):
            continue
        stage = Prefix(r.metric_slots.device)
        layer.prefix_stage = stage
        forward = layer.forward

        def dispatch(
            q, k, v, *, sealed=False, stage=stage, window=layer.window, forward=forward
        ):
            ctx = get_context()
            if ctx.is_prefill and (len(q) < P or stage.end):
                return stage(window, q, k, v, ctx)
            return forward(q, k, v, sealed=sealed)

        layer.forward = dispatch
