from dataclasses import dataclass

import torch

PAGE = 256
MENU = [
    (0, 0, 0),
    (16, 16, 0),
    (32, 32, 0),
    (64, 64, 0),
    (16, 64, 1),
    (16, 64, 4),
    (32, 64, 4),
]
STREAM_MENU = MENU + [(128, 128, 0)]


@dataclass
class PackedCache:
    k: torch.Tensor
    payload: torch.Tensor
    offsets: torch.Tensor
    ranks: torch.Tensor
    decoder: torch.Tensor
    mean: torch.Tensor
    errors: torch.Tensor
    fine_errors: torch.Tensor
    tokens: int
    heads: int
    dim: int
    pages: int
    page_size: int
    base_rank: int
    max_rank: int
    has_bounds: bool = True
    codes: torch.Tensor | None = None
    scales: torch.Tensor | None = None
    bits: int = 16
    edges: int = 2
    key_bits: int = 16
    key_codes: torch.Tensor | None = None
    key_scales: torch.Tensor | None = None

    def memory(self):
        def size(x):
            return x.numel() * x.element_size()

        metadata = sum(
            size(x) for x in (self.offsets, self.ranks, self.errors, self.fine_errors)
        )
        basis = size(self.decoder) + size(self.mean)
        payload = size(self.payload) + sum(
            size(x) for x in (self.codes, self.scales) if x is not None
        )
        keys = size(self.k) + sum(
            size(t) for t in (self.key_codes, self.key_scales) if t is not None
        )
        total = keys + payload + basis + metadata
        dense = (
            2 * size(self.k) * self.pages // self.edges
            if self.key_codes is not None
            else 2 * size(self.k)
        )
        return {
            "key_bytes": keys,
            "value_payload_bytes": payload,
            "basis_bytes": basis,
            "metadata_bytes": metadata,
            "persistent_cache_bytes": total,
            "dense_paged_kv_bytes": dense,
            "cache_ratio": total / dense,
            "page_counts": {
                str(r): int((self.ranks == r).sum()) for r in (0, 16, 32, 64, 128)
            },
        }


def batch_pack(k, v, geo, base, rank, *, bounds=True):
    b, n, h, d = v.shape
    p = n // PAGE
    pages = v.view(b, p, PAGE, h, d).permute(0, 3, 1, 2, 4)
    means = pages.float().mean(-2)
    middle = pages[:, :, 1:-1].float()
    codes = (
        torch.einsum(
            "bhptd,hdr->bhptr",
            middle - means[:, :, 1:-1, None, :],
            geo.encoder[:, :, :rank],
        )
        .to(v.dtype)
        .contiguous()
    )
    edge = PAGE * d
    stride = 2 * edge + (p - 2) * PAGE * rank
    payload = torch.cat(
        (pages[:, :, 0].flatten(2), codes.flatten(2), pages[:, :, -1].flatten(2)), 2
    ).flatten()
    ranks = torch.full((b, h, p), rank, dtype=torch.int32, device=v.device)
    ranks[:, :, [0, -1]] = 0
    offsets = torch.arange(p, device=v.device) * PAGE * rank + edge - PAGE * rank
    offsets[0] = 0
    offsets = offsets + torch.arange(b * h, device=v.device)[:, None] * stride
    decoder = geo.decoder[:, :rank].contiguous()

    def errors(r):
        if not bounds:
            # Utility mode only needs an enabled gate at zero tolerance.
            # These unit gates cannot be used to report error bounds.
            return torch.ones_like(ranks, dtype=torch.float32)
        err = torch.zeros_like(ranks, dtype=torch.float32)
        reconstruction = torch.einsum(
            "bhptr,hrd->bhptd", codes[..., :r].float(), decoder[:, :r]
        )
        diff = middle - (reconstruction + means[:, :, 1:-1, None, :])
        err[:, :, 1:-1] = diff.norm(dim=-1).amax(-1) * 1.0001 + 1e-6
        return err

    return PackedCache(
        k.view(b, p, PAGE, h, d),
        payload,
        offsets.flatten(),
        ranks.flatten(),
        decoder,
        means.contiguous(),
        errors(base).flatten(),
        errors(rank).flatten(),
        n,
        h,
        d,
        p,
        PAGE,
        base,
        rank,
        has_bounds=bounds,
    )


def metadata(c, v, head):
    # Score the change in squared residual, including cross terms with discarded V.
    b, n, h, d = v.shape
    p = n // PAGE
    rank = c.max_rank
    stride = 2 * PAGE * d + (p - 2) * PAGE * rank
    codes = c.payload.view(b, h, stride)[:, :, PAGE * d : -PAGE * d].reshape(
        b, h, p - 2, PAGE, rank
    )
    x = v.view(b, p, PAGE, h, d).permute(0, 3, 1, 2, 4)[:, :, 1:-1].float()

    def moments(r):
        recon = torch.einsum(
            "bhptr,hrd->bhptd", codes[..., :r].float(), c.decoder[:, :r]
        )
        err = x - (recon + c.mean[:, :, 1:-1, None, :])
        projected = (err @ head["basis"]).square().mean(3)
        floor = head["eps"] * err.square().sum(-1).mean(3, keepdim=True)
        return torch.cat((projected, floor), -1)

    f = torch.zeros(b, h, p, 33, device=v.device, dtype=torch.float32)
    f[:, :, 1:-1] = moments(c.base_rank) - moments(rank)
    return head["weight"], f.view(b * h, p, 33)
