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
    if "metric" in plan:
        metric = torch.load(OUT / "metric.pt", map_location="cpu", weights_only=True)
        idx = metric["layer"]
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

        convert(model, plan, counts)
    storage = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
        for t in [*model.parameters(), *model.buffers()]
    }
    return {"removed": counts, "model_mib": sum(storage.values()) / 2**20}
