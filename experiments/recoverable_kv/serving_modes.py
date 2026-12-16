"""Shared benchmark and forced-token checkpoint selection."""

PLANNED = (
    "mixed",
    "vonly",
    "direct",
    "direct_k",
    "adaptive",
    "projected",
    "metric_full",
    "recent",
    "compact",
    "predictive",
    "guarded",
)
MODES = (
    "dense",
    "gradient",
    "kl",
    "kl_mma",
    "stream16",
    "stream8",
    "stream4",
    *PLANNED,
)


def resolve(out, mode):
    if mode not in MODES:
        raise ValueError(mode)
    folder = out.parent / "unified" if mode == "gradient" else out
    if mode in PLANNED:
        folder = out / ("checkpoint" if mode == "mixed" else mode)
    return folder, mode.startswith("stream") or mode in PLANNED
