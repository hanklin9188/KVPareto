"""Residual-sensitive geometry and an actually packed mixed-rank page arena."""
from dataclasses import dataclass

import torch


@dataclass
class Geometry:
    encoder: torch.Tensor   # [kv_heads, dim, max_rank]
    decoder: torch.Tensor   # [kv_heads, max_rank, dim]
    mean: torch.Tensor      # [kv_heads, dim]
    metric: torch.Tensor    # [kv_heads, dim, dim]
    method: str


@torch.no_grad()
def fit_geometry(k, v, q, lengths, output_weight, max_rank=64, method="residual", page_size=256):
    """Fit only on calibration context, with actual causal attention queries.

    residual: attention-read weighting + output projection sensitivity normalized
    by frozen teacher attention-residual variance. This is inspired by FAD, not
    its original loss, and does not assume Euclidean KV variance is importance.
    pca: ordinary unweighted V PCA, for the geometry ablation.
    """
    if method not in ("residual", "pca"):
        raise ValueError("Unknown geometry")
    n, hk, d = v.shape
    hq = q.shape[1]
    if not 0 < max_rank < d or hq % hk:
        raise ValueError("Invalid rank/head grouping")
    group = hq // hk
    kr = k.float().repeat_interleave(group, 1)
    vr = v.float().repeat_interleave(group, 1)
    scores = torch.einsum("bhd,nhd->bhn", q.float(), kr) * d ** -0.5
    mask = torch.arange(n, device=v.device)[None, :] < lengths[:, None]
    scores.masked_fill_(~mask[:, None], -torch.inf)
    probs = scores.softmax(-1)
    attention = torch.einsum("bhn,nhd->bhd", probs, vr)
    residual = attention.flatten(1) @ output_weight.float().T
    variance = residual.var(0, unbiased=False)
    precision = variance.clamp_min(variance.max().clamp_min(1e-8) * 1e-3).reciprocal()
    scaled_weight = output_weight.float() * precision.sqrt()[:, None]
    encoders, decoders, means, metrics = [], [], [], []
    for head in range(hk):
        values = v[:, head].float()
        if method == "residual":
            weights = probs[:, head * group:(head + 1) * group].square().sum((0, 1))
            weights = weights / weights.sum().clamp_min(1e-12)
            w = scaled_weight[:, head * group * d:(head + 1) * group * d].reshape(-1, group, d)
            metric = torch.einsum("ogd,oge->de", w, w)
            eigenvalues, eigenvectors = torch.linalg.eigh(metric)
            eigenvalues = eigenvalues.clamp_min(eigenvalues.max().clamp_min(1e-8) * 1e-4)
            transform = (eigenvectors * eigenvalues.sqrt()) @ eigenvectors.T
            inverse = (eigenvectors * eigenvalues.rsqrt()) @ eigenvectors.T
            metric = transform @ transform
        else:
            weights = torch.full((n,), 1 / n, device=v.device)
            metric = transform = inverse = torch.eye(d, device=v.device)
        mean = values.mean(0)
        deviations = values.clone()
        for start in range(0, n, page_size):
            deviations[start:start + page_size] -= values[start:start + page_size].mean(0)
        centered = deviations @ transform
        covariance = (centered * weights[:, None]).T @ centered
        _, directions = torch.linalg.eigh(covariance)
        basis = directions[:, -max_rank:].flip(1)
        encoders.append(transform @ basis)
        decoders.append(basis.T @ inverse)
        means.append(mean)
        metrics.append(metric)
    return Geometry(torch.stack(encoders).contiguous(), torch.stack(decoders).contiguous(),
                    torch.stack(means).contiguous(), torch.stack(metrics).contiguous(), method)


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

    def memory(self):
        def size(x):
            return x.numel() * x.element_size()
        metadata = sum(size(x) for x in (self.offsets, self.ranks, self.errors, self.fine_errors))
        basis = size(self.decoder) + size(self.mean)
        total = size(self.k) + size(self.payload) + basis + metadata
        dense = 2 * size(self.k)
        return {
            "key_bytes": size(self.k), "value_payload_bytes": size(self.payload),
            "basis_bytes": basis, "metadata_bytes": metadata,
            "persistent_cache_bytes": total, "dense_paged_kv_bytes": dense,
            "cache_ratio": total / dense,
            "page_counts": {str(r): int((self.ranks == r).sum()) for r in (0, 16, 32, 64)},
        }


@torch.no_grad()
def pack_cache(k, v, geometry, page_size=128, distortion=0.1, base_rank=16,
               candidates=(16, 32, 64), force_rank=None, dense_edges=False):
    """Offline sealing of a cache snapshot. Original V is NOT retained here.

    rank=0 means an original BF16 dense page. Other pages contain contiguous
    BF16 codes of exactly their selected width, not max-width padded codes.
    Distortion is a per-page metric MSE ratio, not an end-to-end quality bound.
    """
    if k.shape != v.shape or k.ndim != 3 or not k.is_cuda or k.dtype != torch.bfloat16:
        raise ValueError("Expected CUDA BF16 K,V [tokens, kv_heads, head_dim]")
    n, hk, d = v.shape
    if d not in (64, 128) or page_size not in (64, 128, 256):
        raise ValueError("Unsupported kernel dimension/page size")
    max_rank = geometry.decoder.shape[1]
    if candidates[0] != base_rank or any(r > max_rank or r not in (16, 32, 64) for r in candidates):
        raise ValueError("Invalid rank menu")
    if force_rank is not None and force_rank not in (0, *candidates):
        raise ValueError("Invalid forced rank")
    if distortion < 0:
        raise ValueError("Distortion must be nonnegative")
    pages = (n + page_size - 1) // page_size
    padded_k = torch.zeros((pages * page_size, hk, d), device=k.device, dtype=k.dtype)
    padded_k[:n].copy_(k)
    chunks, offsets, ranks, errors, fine_errors, page_means = [], [], [], [], [], []
    position = 0
    for head in range(hk):
        encoder, decoder, metric = (geometry.encoder[head], geometry.decoder[head], geometry.metric[head])
        for page in range(pages):
            values = v[page * page_size:min((page + 1) * page_size, n), head].float()
            mean = values.mean(0)
            page_means.append(mean)
            codes = ((values - mean) @ encoder).to(v.dtype)
            energy = (values @ metric * values).sum(-1).mean().clamp_min(1e-8)
            rank = 0
            for candidate in candidates:
                error = values - (codes[:, :candidate].float() @ decoder[:candidate] + mean)
                relative = (error @ metric * error).sum(-1).mean() / energy
                if relative.item() <= distortion:
                    rank = candidate
                    break
            if force_rank is not None:
                rank = force_rank
            if dense_edges and page in (0, pages - 1):
                rank = 0
            if rank == 0:
                chunk = torch.zeros((page_size, d), device=v.device, dtype=v.dtype)
                chunk[:len(values)] = values
                coarse_error = fine_error = 0.
            else:
                chunk = torch.zeros((page_size, rank), device=v.device, dtype=v.dtype)
                chunk[:len(values)] = codes[:, :rank]
                coarse = codes[:, :base_rank].float() @ decoder[:base_rank] + mean
                fine = codes[:, :rank].float() @ decoder[:rank] + mean
                # Bounds use actual BF16 codes and FP32 decoder, including codec error.
                coarse_error = (values - coarse).norm(dim=-1).max().item() * 1.0001 + 1e-6
                fine_error = (values - fine).norm(dim=-1).max().item() * 1.0001 + 1e-6
            chunks.append(chunk.flatten())
            offsets.append(position)
            position += chunk.numel()
            ranks.append(rank)
            errors.append(coarse_error)
            fine_errors.append(fine_error)
    device = k.device
    return PackedCache(
        padded_k.view(pages, page_size, hk, d), torch.cat(chunks),
        torch.tensor(offsets, device=device, dtype=torch.int64),
        torch.tensor(ranks, device=device, dtype=torch.int32),
        geometry.decoder, torch.stack(page_means).view(hk, pages, d).contiguous(),
        torch.tensor(errors, device=device, dtype=torch.float32),
        torch.tensor(fine_errors, device=device, dtype=torch.float32),
        n, hk, d, pages, page_size, base_rank, max_rank)


@torch.no_grad()
def reference_output(cache, q, lengths, queue=None):
    """Slow independent PyTorch oracle for the chosen codec and correction tasks."""
    b, hq, d = q.shape
    result = torch.empty_like(q, dtype=torch.float32)
    for batch in range(b):
        length = int(lengths[batch])
        for head in range(hq):
            kv = head // (hq // cache.heads)
            keys = cache.k[:, :, kv].reshape(-1, d)[:length].float()
            probs = ((keys @ q[batch, head].float()) * d ** -0.5).softmax(0)
            chosen = set() if queue is None else set(queue[batch * hq + head].tolist())
            values = []
            for page in range(cache.pages):
                index = kv * cache.pages + page
                rank, offset = int(cache.ranks[index]), int(cache.offsets[index])
                width = rank or d
                payload = cache.payload[offset:offset + cache.page_size * width].view(cache.page_size, width).float()
                if rank:
                    use = rank if page in chosen else cache.base_rank
                    payload = payload[:, :use] @ cache.decoder[kv, :use] + cache.mean[kv, page]
                values.append(payload)
            result[batch, head] = probs @ torch.cat(values)[:length]
    return result
