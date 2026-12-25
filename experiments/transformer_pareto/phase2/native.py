import gc

import torch
from flagship import engine, replay
from nanovllm.utils.context import reset_context, set_context

from evaluation.data import ids
from phase2.precision import convert, transform


def open_engine(plan, b, interactive=False):
    import nanovllm.engine.model_runner as mr

    load = mr.load_model
    manifest = {}

    def wrapped(model, path):
        load(model, path)
        manifest.update(transform(model, plan))
        gc.collect()

    mr.load_model = wrapped
    try:
        arm = ("qc7" if interactive else "q_off") if plan.get("kv") else "dense"
        e = engine(arm, b)
    finally:
        mr.load_model = load
    assert manifest and e.e.model_runner.graphs
    return e, arm, manifest


@torch.inference_mode()
def calibrate():
    e = engine("dense", 1)
    layers = e.e.model_runner.model.model.layers
    samples = {}

    def record(i):
        def hook(m, args, out):
            if len(out) > 256:
                samples[i] = (args[0][::16].clone(), out[::16].clone())

        return hook

    handles = [l.mlp.register_forward_hook(record(i)) for i, l in enumerate(layers)]
    replay(e, [[0, 8064, 1]], ids("train", 8064))
    for h in handles:
        h.remove()
    results = []
    for i, l in enumerate(layers):
        x, y = samples[i]
        entry = {}
        for fmt in ("int8", "fp8", "fp8-int8"):
            up = convert(l.mlp.gate_up_proj, fmt)
            down = convert(l.mlp.down_proj, fmt)
            losses = []
            for pre in (True, False):
                set_context(pre)
                a = x if pre else x[:8]
                z = down(l.mlp.act_fn(up(a)))
                ref = y[: len(z)].float()
                losses.append(
                    float(
                        (z.float() - ref).square().sum()
                        / ref.square().sum().clamp_min(1e-12)
                    )
                )
            reset_context()
            entry[fmt] = max(losses)
        results.append(entry)
    return results
