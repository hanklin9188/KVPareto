"""Fit a local quadratic sensitivity proxy from sampled teacher score gradients."""

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from cache import fit_geometry
from depth import STEPS, N, digest, setup, trace


def gradients(model, ids):
    with torch.no_grad():
        cache = model.model(ids[None, :-STEPS], use_cache=True).past_key_values
    leaves, queries, hooks = [], [], []

    def inject(module, inputs):
        x = inputs[0]
        leaf = torch.zeros_like(x, requires_grad=True)
        leaves.append(leaf)
        return (x + leaf,)

    def query(module, inputs, output):
        q = output.detach().transpose(1, 2)
        rotated, _ = apply_rotary_pos_emb(q, q, cos, sin)
        queries.append(rotated[0].transpose(0, 1).contiguous())

    cos, sin = model.model.rotary_emb(
        model.model.embed_tokens(ids[None, -STEPS:]),
        torch.arange(N - STEPS, N, device="cuda")[None],
    )
    for layer in model.model.layers:
        hooks.extend(
            [
                layer.self_attn.o_proj.register_forward_pre_hook(inject),
                layer.self_attn.q_norm.register_forward_hook(query),
            ]
        )
    try:
        logits = (
            model(ids[None, -STEPS:], past_key_values=cache, use_cache=True)
            .logits[0]
            .float()
        )
        logp = logits.log_softmax(-1)
        sampled = torch.multinomial(logp.detach().exp(), 1)
        grads = torch.autograd.grad(logp.gather(1, sampled).sum(), leaves)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.stack(queries).float(), torch.stack(grads).float().reshape(
        28, STEPS, 16, 128
    )


def fit(q, g):
    q, g = q.flatten(0, 1), g.flatten(0, 1)
    scale = g.square().mean().sqrt().clamp_min(1e-10)
    g = g / scale
    basis = torch.linalg.eigh(g.T @ g).eigenvectors[:, -32:].contiguous()
    target = (g @ basis).square()
    weight = torch.nn.Parameter(torch.randn(32, 128, device="cuda") * 0.02)
    opt = torch.optim.AdamW([weight], lr=0.002)
    for _ in range(150):
        idx = torch.randint(len(q), (512,), device="cuda")
        c2 = (q[idx] @ weight.T).square()
        loss = (c2.log1p() - target[idx].log1p()).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    weight = weight.detach()
    power = (q @ weight.T).square().mean(0)
    weight = weight * (target.mean(0) / power.clamp_min(1e-8)).sqrt()[:, None]
    return {"basis": basis, "weight": weight.contiguous(), "scale": scale, "eps": 0.001}


def main():
    torch.manual_seed(42)
    args, model, read = setup()
    model.requires_grad_(False)
    ids = read("train", N * 5)
    pairs = [gradients(model, block) for block in ids[N:].split(N)]
    q, g = (torch.cat(values, dim=1) for values in zip(*pairs))
    assert torch.isfinite(g).all() and (g.square().sum((1, 2, 3)) > 0).all()
    heads = [fit(qi, gi) for qi, gi in zip(q, g)]
    with torch.no_grad():
        traces, _ = trace(model, ids[:N])
        lengths = torch.arange(N - STEPS + 1, N + 1, device="cuda", dtype=torch.int32)
        geos = [
            vars(fit_geometry(k, v, query, lengths, layer.self_attn.o_proj.weight))
            for (k, v, query), layer in zip(traces, model.model.layers)
        ]
    torch.save(
        {"heads": heads, "geos": geos, "train": digest(ids)}, args.out / "fit.pt"
    )


if __name__ == "__main__":
    main()
