"""Build benchmark-only layouts. The original Compact serving API is unchanged."""

import json
from pathlib import Path

ROOT = Path(__file__).parent / "results"
MODES = ("tight", "fused_tight", "gpu_tight", "quality_tight", "fused3", "gpu_select")


def layout(out, mode):
    if mode in ("qc", "qc_add"):
        from qc_design import design

        decision = json.loads((out / "decision.json").read_text())
        key = "robust" if mode == "qc" else "additive"
        return design()[decision[key]]["layout"]
    if mode in ("tight", "fused_tight"):
        p = json.loads((ROOT / "hash/plans.json").read_text())["tight"]
        return [
            [n, k, v, 0] for n, k, v in zip(p["groups"], p["k"], p["v"], strict=True)
        ]
    if mode == "fused3":
        return json.loads((ROOT / "selective/plans.json").read_text())["plans"][
            "select3"
        ]
    return json.loads((out / "gpu_plans.json").read_text())[mode]["layout"]


def install(out, mode):
    import torch
    from nanovllm.recoverable import serving

    from selective_kernel import GroupedWindow

    plan = layout(out, mode)
    folder = out / mode
    folder.mkdir(exist_ok=True)
    spec = {"plan": [0 if k == v == 16 else 7 for n, k, v, d in plan]}
    for i, key in enumerate(("key_bits", "value_bits", "delay_pages"), 1):
        spec[key] = [x[i] for x in plan]
    (folder / "allocation.json").write_text(json.dumps(spec, indent=2))
    original = serving.allocate

    def allocate(runner):
        original(runner)
        state = torch.load(out / "geometry.pt", map_location="cpu", weights_only=True)
        if (
            state["hash"]
            != json.loads((ROOT / "selective/grid.json").read_text())["fit_hash"]
        ):
            raise ValueError("Calibration mismatch")
        modules = [m for m in runner.model.modules() if hasattr(m, "window")]
        for m, row, g in zip(modules, plan, state["layers"], strict=True):
            if row[0] < 256:
                m.k_cache = m.v_cache = torch.tensor([], device="cuda")
                if mode == "tight":
                    m.window = GroupedWindow(
                        runner.metric_slots, row, {k: v.cuda() for k, v in g.items()}
                    )
                else:
                    from fused_page import FusedWindow

                    m.window = FusedWindow(runner.metric_slots, row, g)

    serving.allocate = allocate
    return folder
