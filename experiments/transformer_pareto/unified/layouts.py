"""Disjoint choices, one option per family plus the original representation."""

from itertools import product

from search.menu import menu


def families(size):
    blocks = [
        {"qc7": {"kv": True}, "kv224": {"kv": True, "layout": [224, 8, 8, 0]}},
        {"mlp8": {"mlp": 8}, "mlp4": {"mlp": 4}},
        {"attention8": {"attention": 8}},
        {"head8": {"head": 8}},
        {f"metric_{m}": {"metric": m} for m in ("neutral", "static", "dynamic")},
    ]
    blocks[-1]["rank8"] = {"metric": "dynamic", "rank": 8}
    if size == "full":
        for width in (128, 192, 224):
            for kb, vb in [(8, 8), (8, 4), (4, 4)]:
                if width == 224 and vb == 8:
                    continue
                blocks[0][f"kv{width}k{kb}v{vb}"] = {
                    "kv": True,
                    "layout": [width, kb, vb, 0],
                }
        blocks[1]["select8"] = {"mlp": 8, "only_selected": True}
        blocks[2]["attention4"] = {"attention": 4}
        blocks[3]["head4"] = {"head": 4}
        for count in (128, 256, 512, 1024):
            for method in ("output", "prune"):
                key = method + str(count)
                blocks[4][key] = menu()[key]
        for r in (16, 32):
            blocks[4][f"rank{r}"] = {"metric": "dynamic", "rank": r}
        for k in ("adaptive_output1", "adaptive_prune1", "adaptive_output28"):
            blocks[4][k] = menu()[k]
    for option in blocks[4].values():
        option.pop("kv", None)
    return blocks


def plan(names, blocks):
    result = {}
    for block in blocks:
        present = set(names) & block.keys()
        if len(present) > 1:
            raise ValueError(names)
        for key in present:
            result.update(block[key])
    if set(names) - set().union(*blocks):
        raise ValueError(names)
    return result


def combinations(blocks):
    for row in product(*[[None, *b] for b in blocks]):
        yield tuple(k for k in row if k)


def label(names):
    return "__".join(names) or "bf16"
