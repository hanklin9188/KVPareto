"""Vectorize final-logit interventions over a shared, immutable prefill prefix."""

import torch
from flash_attn import flash_attn_func

from layer_native import N, generate
from layer_solver import OPTIONS


def quant(z, bits, axis):
    x = z.clone()
    middle = x[256 : N - 256].view(-1, 256, *z.shape[1:])
    f = middle.float()
    scale = f.abs().amax(axis, keepdim=True).clamp_min(1e-10) / (2 ** (bits - 1) - 1)
    middle.copy_((f / scale).round() * scale)
    return x


def attention(q, k, v, past_k, past_v):
    # All scenarios share the same past within this bit group. The current
    # token's K and V are different in each scenario, so merge it separately.
    prefix, lse, _ = flash_attn_func(
        q[None], past_k[None], past_v[None], return_attn_probs=True
    )
    group = q.shape[1] // k.shape[1]
    score = (q.float() * k.repeat_interleave(group, 1).float()).sum(-1) * q.shape[
        -1
    ] ** -0.5
    alpha = (score - lse[0].T).sigmoid()[..., None]
    return torch.lerp(
        prefix[0].float(), v.repeat_interleave(group, 1).float(), alpha
    ).to(q.dtype)


@torch.inference_mode()
def probe(engine, ids, choices):
    model = engine.model_runner.model
    layers = [m for m in model.modules() if hasattr(m, "window")]
    cache = []

    def remember(module, args):
        cache.append(tuple(x.contiguous().clone() for x in args[1:]))

    handles = [m.register_forward_pre_hook(remember) for m in layers]
    try:
        generate(engine, [ids[:-1]], 1)
    finally:
        for h in handles:
            h.remove()
    assert len(cache) == len(layers)

    def intervention(i):
        indices = [
            torch.tensor(
                [j for j, row in enumerate(choices) if row[i] == a],
                device="cuda",
                dtype=torch.long,
            )
            for a in range(-1, len(OPTIONS))
        ]

        def forward(module, args, output):
            q, k, v = args
            pk, pv = cache[i]
            assert len(pk) == len(ids) - 1
            keys = {b: quant(pk, b, 1) for b in (4, 8)}
            values = {b: quant(pv, b, 3) for b in (4, 8)}
            for a, idx in enumerate(indices, -1):
                if not len(idx):
                    continue
                x, y = (
                    (pk, pv)
                    if a == -1
                    else (keys[OPTIONS[a][0]], values[OPTIONS[a][1]])
                )
                output[idx] = attention(q[idx], k[idx], v[idx], x, y)
            return output

        return forward

    # Replace the attention call, bypassing all mutable decode buffers.
    def replacement(m, fn):
        def call(q, k, v):
            return fn(m, (q, k, v), torch.empty_like(q))

        return call

    try:
        for i, m in enumerate(layers):
            m.forward = replacement(m, intervention(i))
        x = torch.full((len(choices),), ids[-1], device="cuda", dtype=torch.long)
        hidden = model(x, torch.full_like(x, len(ids) - 1))
        rows = []
        for chunk in hidden.split(64):
            lp = model.compute_logits(chunk).float().log_softmax(-1)
            if not rows:
                teacher = lp[:1].clone()
                prob = teacher.exp()
            rows.append((prob * (teacher - lp)).sum(-1))
        return torch.cat(rows).cpu().tolist()
    finally:
        for m in layers:
            if "forward" in vars(m):
                del m.forward
