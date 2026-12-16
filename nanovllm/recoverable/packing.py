"""Per-layer buffers for full-width KV pages."""

from dataclasses import dataclass, fields

import torch

PAGE = 256


@dataclass
class PackedCache:
    k: torch.Tensor
    payload: torch.Tensor
    offsets: torch.Tensor
    packed: torch.Tensor
    pages: int
    edges: int
    key_bits: int
    bits: int
    codes: torch.Tensor | None = None
    scales: torch.Tensor | None = None
    key_codes: torch.Tensor | None = None
    key_scales: torch.Tensor | None = None

    def memory(self):
        arrays = (getattr(self, f.name) for f in fields(self))
        return {
            "persistent_cache_bytes": sum(
                a.nbytes for a in arrays if isinstance(a, torch.Tensor)
            )
        }
