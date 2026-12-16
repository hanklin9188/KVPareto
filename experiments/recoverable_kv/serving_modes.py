"""Shared benchmark and forced-token plan selection."""

MODES = (
    "dense",
    "compact",
    "direct",
    "direct_k",
    "adaptive",
    "projected",
    "recent",
    "predictive",
    "guarded",
)


def resolve(out, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return out / mode, mode != "dense"
