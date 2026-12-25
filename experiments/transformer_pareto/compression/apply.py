import torch

from compression.layout import shrink
from evaluation.data import OUT


@torch.no_grad()
def transform(model, plan):
    assert len(model.model.layers) == 28
    bank = torch.load(OUT / "bank.pt", weights_only=True) if "method" in plan else {}
    from search.allocate import allocate

    counts = (
        allocate(bank, plan["units"])
        if "units" in plan
        else [plan.get("count", 0)] * 28
    )
    correction = None
    if plan.get("only_selected"):
        selected = allocate(torch.load(OUT / "bank.pt", weights_only=True), 4)
    if "metric" in plan:
        metric = torch.load(OUT / "metric.pt", map_location="cpu", weights_only=True)
        idx = metric["layer"]
        if plan.get("rank"):
            from unified.repair import repair

            w = model.model.layers[idx].mlp.down_proj.weight
            z = torch.load(OUT / "activations.pt", weights_only=True, mmap=True)[idx][
                0
            ][:1024].cuda()
            correction = repair(
                z,
                w,
                [v.cuda() for v in metric["layouts"][plan["metric"]]],
                plan["rank"],
            )
        shrink(
            model.model.layers[idx].mlp,
            [v.cuda() for v in metric["layouts"][plan["metric"]]],
        )
        counts[idx] = 128
    for i, l in enumerate(model.model.layers):
        if counts[i] and bank:
            layout, _ = bank[i, counts[i], plan["method"]]
            shrink(l.mlp, [v.cuda() for v in layout])
    if any(k in plan for k in ["mlp", "head", "attention"]):
        from compression.weights import convert

        convert(model, plan, counts, selected if plan.get("only_selected") else None)
    if correction is not None:
        from unified.repair import Repaired

        layer = model.model.layers[idx].mlp
        layer.down_proj = Repaired(layer.down_proj, *correction)
    storage = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
        for t in [*model.parameters(), *model.buffers()]
    }
    return {"removed": counts, "model_mib": sum(storage.values()) / 2**20}
