"""Offline post-RoPE KV grouping. Tensors are [KV head, page, token, channel]."""

import math

import torch

METHODS = (
    "random",
    "simhash",
    "pca",
    "kmeans",
    "query_hash",
    "query_cluster",
    "guided",
)
SIZES = (224, 192, 128, 64, 32)


def geometry(keys, queries, seed):
    # Pool all GQA queries per KV head. F F^T = E[qq^T] / d.
    h, d = keys.shape[-2:]
    if queries.size(-2) % h:
        raise ValueError("Query heads must be divisible by KV heads")
    q = (
        queries.reshape(-1, h, queries.size(-2) // h, d)
        .transpose(0, 1)
        .reshape(h, -1, d)
        .float()
    )
    f = q.transpose(1, 2) / math.sqrt(d * q.size(1))
    x = keys.transpose(0, 1).float()
    mean = x.mean(1, keepdim=True)
    z = x - mean
    _, axes = torch.linalg.eigh(z.transpose(1, 2) @ z)
    rng = torch.Generator(device=x.device).manual_seed(seed)

    def rand(n):
        return torch.randn(h, n, 16, device=x.device, generator=rng)

    return {
        "f": f,
        "mean": mean,
        "pca": axes[:, :, -16:].flip(-1),
        "simhash": rand(d),
        "query_hash": f @ rand(f.size(-1)),
        "seed": seed,
    }


def take(x, index):
    return x.gather(-2, index.unsqueeze(-1).expand(*index.shape, x.size(-1)))


def centers(x, labels, n):
    counts = x.new_zeros(*x.shape[:-1], 1)[..., :n, :].contiguous()
    counts.scatter_add_(
        -2, labels[..., None], torch.ones_like(labels[..., None], dtype=x.dtype)
    )
    sums = x.new_zeros(*counts.shape[:-1], x.size(-1))
    sums.scatter_add_(-2, labels[..., None].expand_as(x), x)
    return sums / counts.clamp_min(1), counts


def cluster(x, order, n):
    # Anchored Lloyd iterations guarantee n nonempty clusters even for identical keys.
    anchors = order[..., :n]
    c = take(x, anchors)
    ids = torch.arange(n, device=x.device).expand_as(anchors)
    for _ in range(3):
        dist = c.square().sum(-1).unsqueeze(-2) - 2 * (x @ c.transpose(-1, -2))
        labels = dist.argmin(-1).scatter_(-1, anchors, ids)
        c, _ = centers(x, labels, n)
    return labels


def labels_for(k, v, g, method, n):
    if n == 256:
        return torch.arange(256, device=k.device).expand(k.shape[:-1])
    if n not in SIZES or method not in METHODS:
        raise ValueError((method, n))
    if method in ("random", "kmeans", "query_cluster"):
        rng = torch.Generator(device=k.device).manual_seed(g["seed"])
        order = torch.rand(k.shape[:-1], device=k.device, generator=rng).argsort(-1)
        if method != "random":
            x = k if method == "kmeans" else k @ g["f"][:, None]
            return cluster(x, order, n)
    else:
        key = "query_hash" if method == "guided" else method
        x = k - g["mean"][:, None] if method == "pca" else k
        signs = (x @ g[key][:, None]) >= 0
        weights = 2 ** torch.arange(15, -1, -1, device=k.device)
        order = (signs * weights).sum(-1).argsort(dim=-1, stable=True)
    # At 224/192 keep the least recoverable pairs as separate entries.
    if method == "guided":
        blocks = order.unflatten(-1, (-1, 2))
        # Compare candidate neighbours across (as well as within) hash boundaries.
        z = k @ g["f"][:, None]
        vs = v.square().mean((-2, -1), keepdim=True).clamp_min(1e-12)

        def pair_cost(y):
            y = take(y, order).unflatten(-2, (-1, 2))
            return (y[..., 0, :] - y[..., 1, :]).square()

        cost = pair_cost(z).sum(-1) * (1 + pair_cost(v).mean(-1) / vs.squeeze(-1))
        if n > 128:
            pair_order = cost.argsort(dim=-1, stable=True)
            order = take(blocks, pair_order).flatten(-2)
        else:
            # Within hash neighbourhoods, greedily match the first unmatched item with the
            # lowest expected logit / value distortion partner.
            def distances(y):
                y = take(y, order).unflatten(-2, (-1, 16))
                a = y.square().sum(-1, keepdim=True)
                return (
                    a + a.transpose(-1, -2) - 2 * (y @ y.transpose(-1, -2))
                ).clamp_min(0)

            score = distances(z) * (1 + distances(v) / (v.size(-1) * vs.unsqueeze(-1)))
            used = torch.zeros_like(score[..., 0], dtype=torch.bool)
            picks = []
            for _ in range(16 // (256 // n)):
                i = used.int().argmin(-1, keepdim=True)
                used.scatter_(-1, i, True)
                j = (
                    take(score, i)
                    .squeeze(-2)
                    .masked_fill(used, torch.inf)
                    .topk(256 // n - 1, largest=False)
                    .indices
                )
                used.scatter_(-1, j, True)
                picks.extend([i, j])
            order = (
                order.unflatten(-1, (-1, 16))
                .gather(-1, torch.cat(picks, -1))
                .flatten(-2)
            )
    i = torch.arange(256, device=k.device)
    if n > 128:
        pairs = 256 - n
        ids = torch.where(i < 2 * pairs, i // 2, i - pairs)
    else:
        ids = i // (256 // n)
    return torch.empty_like(order).scatter_(-1, order, ids.expand_as(order))


def pack(x, bits, axis):
    if bits == 16:
        return x.bfloat16(), None
    if bits not in (4, 8):
        raise ValueError(bits)
    limit = 2 ** (bits - 1) - 1
    scale = (x.abs().amax(axis, keepdim=True) / limit).clamp_min(1e-12)
    q = (x / scale + 0.5).floor().clamp(-limit, limit).to(torch.int8)
    if bits == 4:
        q = (q[..., ::2] & 15) | (q[..., 1::2] << 4)
    return q, scale


def unpack(pair, bits):
    x, scale = pair
    if bits == 16:
        return x
    if bits == 4:
        x = torch.stack([(x << 4) >> 4, x >> 4], -1).flatten(-2)
    return (x.float() * scale).bfloat16()


def aggregate(k, v, labels, n, kb, vb):
    if n < 256:
        k, count = centers(k, labels, n)
        v, _ = centers(v, labels, n)
        count = count.squeeze(-1).byte()
    else:
        count = None
    a, b = pack(k, kb, -2), pack(v, vb, -1)
    size = sum(t.numel() * t.element_size() for t in (*a, *b, count) if t is not None)
    return unpack(a, kb), unpack(b, vb), count, size


def attention(q, k, v, count):
    logits = q.float() @ k.float().transpose(-1, -2) / math.sqrt(k.size(-1))
    if count is not None:
        logits += count.float().log().unsqueeze(-2)
    return logits.softmax(-1) @ v.float()


def gated_pairs(k, v, g, threshold=1.0):
    """Reject unsafe pairs, preserving both tokens. Return a BF16 oracle and payload bytes."""
    labels = labels_for(k, v, g, "guided", 128)
    order = labels.argsort(dim=-1, stable=True)
    a, b = take(k, order), take(v, order)
    dk = a[..., ::2, :] - a[..., 1::2, :]
    dv = b[..., ::2, :] - b[..., 1::2, :]
    vs = v.square().mean((-2, -1)).clamp_min(1e-12)
    score = (dk @ g["f"][:, None]).square().sum(-1) * (
        1 + dv.square().mean(-1) / vs[..., None]
    )
    merge = score <= threshold
    first = merge.new_ones(merge.shape)
    keep = torch.stack([first, ~merge], -1).flatten(-2)
    # One offset per (head,page) plus the end sentinel.
    offsets = torch.nn.functional.pad(
        keep.sum(-1).flatten().cumsum(0, dtype=torch.int32), (1, 0)
    )
    counts = torch.stack([1 + merge.int(), first.int()], -1).flatten(-2)[keep].byte()

    def compact(y):
        mean = (y[..., ::2, :] + y[..., 1::2, :]) * 0.5
        y[..., ::2, :] = torch.where(merge[..., None], mean, y[..., ::2, :])
        packed = y[keep].bfloat16()
        idx = keep.flatten().long().cumsum(0).view_as(keep) - 1
        return take(packed[idx], order.argsort(-1)), packed.nbytes

    ck, ks = compact(a)
    cv, vs = compact(b)
    return ck, cv, ks + vs + counts.nbytes + offsets.nbytes
