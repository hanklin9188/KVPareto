"""Fixed-topology, GPU-selected refinement for mixed-rank value-cache pages.

Supports private fixed-batch windows and shared snapshots. Keys remain dense.
All routing metadata and correction queues reside on the GPU during replay.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _base(Q, K, Payload, Offsets, Ranks, Decoder, Mean, Lengths, O, M, L, Weights, PRIVATE: tl.constexpr,
          HQ: tl.constexpr, HK: tl.constexpr, PAGES: tl.constexpr,
          PAGE: tl.constexpr, D: tl.constexpr, MAXR: tl.constexpr,
          BASE: tl.constexpr, SCALE: tl.constexpr):
    row, page = tl.program_id(0), tl.program_id(1)
    head = row % HQ
    kv = head // (HQ // HK)
    batch = row // HQ
    seq = batch if PRIVATE else 0
    t, d = tl.arange(0, PAGE), tl.arange(0, D)
    length = tl.load(Lengths + batch)
    valid = page * PAGE + t < length
    q = tl.load(Q + row * D + d)
    k = tl.load(K + (((seq * PAGES + page) * PAGE + t[:, None]) * HK + kv) * D + d[None, :],
                valid[:, None], other=0)
    score = tl.sum(k.to(tl.float32) * q[None, :].to(tl.float32), 1) * SCALE
    score = tl.where(valid, score, -1.0e30)
    m = tl.max(score, 0)
    w = tl.where(valid, tl.exp(score - m), 0.)
    l = tl.sum(w, 0)
    index = (seq * HK + kv) * PAGES + page
    offset, rank = tl.load(Offsets + index), tl.load(Ranks + index)
    if rank == 0:
        v = tl.load(Payload + offset + t[:, None] * D + d[None, :], valid[:, None], other=0)
        out = tl.sum(w[:, None] * v.to(tl.float32), 0)
    else:
        r = tl.arange(0, BASE)
        z = tl.load(Payload + offset + t[:, None] * rank + r[None, :], valid[:, None], other=0)
        code = tl.sum(w[:, None] * z.to(tl.float32), 0)
        decoder = tl.load(Decoder + kv * MAXR * D + r[:, None] * D + d[None, :])
        out = tl.sum(code[:, None] * decoder, 0) + l * tl.load(Mean + index * D + d)
    if Weights is not None:
        tl.store(Weights + (row * PAGES + page) * PAGE + t, w / tl.maximum(l, 1.e-20))
    tl.store(O + (row * PAGES + page) * D + d, out / tl.maximum(l, 1.e-20))
    tl.store(M + row * PAGES + page, m)
    tl.store(L + row * PAGES + page, l)


@tr.jit
def _select(M, L, Errors, FineErrors, Ranks, Mass, Queue, Bounds, Counts, Tolerance, Q, W, Features,
            MODE: tl.constexpr, R: tl.constexpr, PRIVATE: tl.constexpr,
            HQ: tl.constexpr, HK: tl.constexpr, PAGES: tl.constexpr,
            BASE: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
            BUDGET: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    kv = (row % HQ) // (HQ // HK)
    if PRIVATE:
        kv += (row // HQ) * HK
    p = tl.arange(0, BLOCK)
    mask = p < PAGES
    m = tl.load(M + row * PAGES + p, mask, other=-1.e30)
    l = tl.load(L + row * PAGES + p, mask, other=0.)
    u = l * tl.exp(m - tl.max(m, 0))
    mass = u / tl.maximum(tl.sum(u, 0), 1.e-20)
    error = tl.load(Errors + kv * PAGES + p, mask, other=0.)
    fine = tl.load(FineErrors + kv * PAGES + p, mask, other=0.)
    rank = tl.load(Ranks + kv * PAGES + p, mask, other=0)
    bound = tl.sum(mass * error, 0)
    tolerance = tl.load(Tolerance)
    gain = mass * tl.maximum(error - fine, 0.)
    # Analytic work proxy: reread K, read extra codes, and project extra rank.
    cost = PAGE * D + PAGE * tl.maximum(rank - BASE, 0) + D * tl.maximum(rank - BASE, 0)
    score = tl.where(mask & (rank > BASE) & (gain > 0), gain / cost, -1.)
    if MODE != "bound":
        priority = mass * mass
        if MODE == "metric" or MODE == "utility":
            d = tl.arange(0, D)
            r = tl.arange(0, R)
            q = tl.load(Q + row * D + d).to(tl.float32)
            w = tl.load(W + r[:, None] * D + d[None, :])
            coeff = tl.sum(w * q[None, :], 1)
            start = (kv * PAGES + p) * (R + 1)
            a = tl.load(Features + start[:, None] + r[None, :], mask[:, None], 0.)
            floor = tl.load(Features + start + R, mask, 0.)
            priority *= tl.sum(a * (coeff * coeff)[None, :], 1) + floor
        score = tl.where(score > 0., priority / cost, -1.)
    if MODE == "utility":
        # Only spend work on positive predicted gains worth >=1% of the best.
        score = tl.where(mask & (rank > BASE), priority / cost, -1.)
        cutoff = tl.maximum(0., tl.max(score, 0) * .01)
        score = tl.where(score > cutoff, score, -1.)
    count = 0
    for slot in range(BUDGET):
        maximum = tl.max(score, 0)
        chosen = tl.min(tl.where(score == maximum, p, 2147483647), 0)
        active = (bound > tolerance) & (maximum > 0.)
        tl.store(Queue + row * BUDGET + slot, tl.where(active, chosen, -1))
        selected = (p == chosen) & active
        bound -= tl.sum(tl.where(selected, gain, 0.), 0)
        score = tl.where(selected, -1., score)
        count += active.to(tl.int32)
    tl.store(Mass + row * PAGES + p, mass, mask)
    tl.store(Bounds + row, tl.maximum(bound, 0.))
    tl.store(Counts + row, count)


@tr.jit
def _load_codes(Codes, Scales, offset, t, r, valid, R: tl.constexpr, BITS: tl.constexpr, TOKEN: tl.constexpr=False):
    loc = offset + t[:, None] * R + r[None, :]
    if BITS == 16:
        return tl.load(Codes + loc, valid[:, None], 0.)
    else:
        if TOKEN:
            scale = tl.load(Scales + offset // R + t)[:, None]
        else:
            scale = tl.load(Scales + (offset // (256 * R)) * R + r)[None, :]
        if BITS == 4:
            byte = tl.load(Codes + loc // 2, valid[:, None], 0).to(tl.int32)
            nibble = (byte >> (4 * (r[None, :] % 2))) & 15
            value = (nibble ^ 8) - 8
        else:
            value = tl.load(Codes + loc, valid[:, None], 0)
        return (value.to(tl.float32) * scale).to(tl.bfloat16)


@tr.jit
def _key_page(K,KeyCodes,KeyScales,Ranks,seq,kv,page,valid,t,d,P:tl.constexpr,H:tl.constexpr,T:tl.constexpr,D:tl.constexpr,KB:tl.constexpr,E:tl.constexpr=2):
    if KB==16:
        key=tl.load(K+(((seq*P+page)*T+t[:,None])*H+kv)*D+d[None,:],valid[:,None],0)
    else:
        rank=tl.load(Ranks+(seq*H+kv)*P+page)
        if rank==0:
            phys=seq*E+tl.where(page==0,0,1+(page-1)%(E-1))
            key=tl.load(K+((phys*T+t[:,None])*H+kv)*D+d[None,:],valid[:,None],0)
        else:
            ci=(seq*H+kv)*(P-E)+page-1
            key=_load_codes(KeyCodes,KeyScales,ci*T*D,t,d,valid,D,KB)
    return key


@tr.jit
def _correct(KeyCodes,KeyScales,KB:tl.constexpr,Q, K, Payload, Offsets, Ranks, Decoder, Lengths, Queue, M, L, Correction, Codes, Scales, BITS: tl.constexpr, PRIVATE: tl.constexpr,
             HQ: tl.constexpr, HK: tl.constexpr, PAGES: tl.constexpr,
             PAGE: tl.constexpr, D: tl.constexpr, BASE: tl.constexpr,
             MAXR: tl.constexpr, BUDGET: tl.constexpr, SCALE: tl.constexpr):
    row, slot = tl.program_id(0), tl.program_id(1)
    page = tl.load(Queue + row * BUDGET + slot)
    d = tl.arange(0, D)
    if page >= 0:
        kv = (row % HQ) // (HQ // HK)
        t, r = tl.arange(0, PAGE), tl.arange(0, MAXR)
        seq = row // HQ if PRIVATE else 0
        length = tl.load(Lengths + row // HQ)
        valid = page * PAGE + t < length
        q = tl.load(Q + row * D + d)
        k = _key_page(K,KeyCodes,KeyScales,Ranks,seq,kv,page,valid,t,d,PAGES,HK,PAGE,D,KB)
        score = tl.sum(k.to(tl.float32) * q[None, :].to(tl.float32), 1) * SCALE
        m, l = tl.load(M + row * PAGES + page), tl.load(L + row * PAGES + page)
        w = tl.where(valid, tl.exp(score - m), 0.) / tl.maximum(l, 1.e-20)
        index = (seq * HK + kv) * PAGES + page
        offset, rank = tl.load(Offsets + index), tl.load(Ranks + index)
        if Codes is not None:
            z = _load_codes(Codes, Scales, offset, t, r, valid, MAXR, BITS)
        else:
            z = tl.load(Payload + offset + t[:, None] * rank + r[None, :],
                    valid[:, None] & (r[None, :] >= BASE) & (r[None, :] < rank), other=0.)
        code = tl.sum(w[:, None] * z.to(tl.float32), 0)
        decoder = tl.load(Decoder + kv * MAXR * D + r[:, None] * D + d[None, :],
                          (r[:, None] >= BASE) & (r[:, None] < rank), other=0.)
        delta = tl.sum(code[:, None] * decoder, 0)
        tl.store(Correction + (row * BUDGET + slot) * D + d, delta)
    else:
        tl.store(Correction + (row * BUDGET + slot) * D + d, 0.)


@tr.jit
def _merge(O, Mass, Queue, Correction, Output,
           PAGES: tl.constexpr, D: tl.constexpr, BUDGET: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    p, d = tl.arange(0, BLOCK), tl.arange(0, D)
    mass = tl.load(Mass + row * PAGES + p, p < PAGES, other=0.)
    values = tl.load(O + (row * PAGES + p[:, None]) * D + d[None, :], p[:, None] < PAGES, other=0.)
    out = tl.sum(mass[:, None] * values, 0)
    for slot in range(BUDGET):
        page = tl.load(Queue + row * BUDGET + slot)
        weight = tl.load(Mass + row * PAGES + page, page >= 0, other=0.)
        delta = tl.load(Correction + (row * BUDGET + slot) * D + d)
        out += weight * delta
    tl.store(Output + row * D + d, out)


@tr.jit
def _mma_base(KeyCodes,KeyScales,KB:tl.constexpr,Q, K, Payload, Offsets, Ranks, Decoder, Mean, Lengths, O, M, L, Weights, Codes, Scales, BITS: tl.constexpr,
              P: tl.constexpr, R: tl.constexpr, MAXR: tl.constexpr, E: tl.constexpr):
    # One KV head and its two query heads. Pad only the register tile for MMA.
    group, page = tl.program_id(0), tl.program_id(1)
    batch, kv = group // 8, group % 8
    i, d = tl.arange(0, 16), tl.arange(0, 128)
    t = tl.arange(0, 256)
    row = group * 2 + i
    valid = page * 256 + t < tl.load(Lengths + batch)
    q = tl.load(Q + row[:, None] * 128 + d[None, :], i[:, None] < 2, 0)
    k = _key_page(K,KeyCodes,KeyScales,Ranks,batch,kv,page,valid,t,d,P,8,256,128,KB,E)
    scores = tl.dot(q, tl.trans(k)) * 0.08838834764831845
    scores = tl.where(valid[None, :], scores, -1.e30)
    m = tl.max(scores, 1)
    w = tl.where(valid[None, :], tl.exp(scores - m[:, None]), 0.)
    l = tl.sum(w, 1)
    inv = 1. / tl.maximum(l, 1.e-20)
    idx = group * P + page
    off, rank = tl.load(Offsets + idx), tl.load(Ranks + idx)
    if rank == 0:
        v = tl.load(Payload + off + t[:, None] * 128 + d[None, :], valid[:, None], 0)
        out = tl.dot(w.to(tl.bfloat16), v)
    else:
        r = tl.arange(0, R)
        if MAXR == 128:
            v = _load_codes(Codes, Scales, off, t, r, valid, MAXR, BITS, True)
            out = tl.dot(w.to(tl.bfloat16), v)
        elif Codes is not None:
            z = _load_codes(Codes, Scales, off, t, r, valid, MAXR, BITS)
        else:
            z = tl.load(Payload + off + t[:, None] * rank + r[None, :], valid[:, None], 0)
        if MAXR != 128:
            code = tl.dot(w.to(tl.bfloat16), z)
            dec = tl.load(Decoder + (kv * MAXR + r[:, None]) * 128 + d[None, :])
            out = tl.dot(code.to(tl.bfloat16), dec.to(tl.bfloat16))
            out += l[:, None] * tl.load(Mean + idx * 128 + d)[None, :]
    dst = row * P + page
    if Weights is not None:
        tl.store(Weights + dst[:, None] * 256 + t[None, :], w * inv[:, None], i[:, None] < 2)
    tl.store(O + dst[:, None] * 128 + d[None, :], out * inv[:, None], i[:, None] < 2)
    tl.store(M + dst, m, i < 2)
    tl.store(L + dst, l, i < 2)


class Reader:
    """Buffers are allocated once; run() has no host reads or allocations.

    BUDGET caps correction tasks per query head, not their exact GPU latency.
    For fused zero-budget reads, mass, bounds and counts are unavailable.
    Interpret bounds only when cache.has_bounds is true.
    """
    def __init__(self, cache, q, lengths, budget=4, tolerance=0.05, *, mode="bound", routing=None, fused=False, tensor_core=False):
        if budget < 0 or budget > cache.pages or tolerance < 0:
            raise ValueError("Invalid budget/tolerance")
        if q.ndim != 3 or q.shape[-1] != cache.dim or q.shape[1] % cache.heads:
            raise ValueError("Expected [batch, query_heads, head_dim] with valid GQA grouping")
        if lengths.shape != (q.shape[0],) or not bool(((lengths > 0) & (lengths <= cache.tokens)).all()):
            raise ValueError("Invalid context lengths")
        if mode not in ("bound", "mass", "metric", "utility"):
            raise ValueError("Invalid routing mode")
        if not cache.has_bounds and (tolerance or (budget and mode != "utility")):
            raise ValueError("Unbounded serving pages require zero tolerance and utility routing")
        self.private = cache.k.ndim == 5
        if self.private and cache.k.shape[0] != q.size(0):
            raise ValueError("Private KV batches require one sequence per row")
        if cache.key_codes is not None and (not tensor_core or (fused and budget)):
            raise ValueError("Packed keys need the streaming MMA reader")
        self.tensor_core = tensor_core
        if tensor_core and (not self.private or q.shape[1:] != (16,128) or cache.heads != 8
                            or cache.page_size != 256 or cache.base_rank not in (16,32,64,128)
                            or any(t.dtype != torch.bfloat16 for t in (q,cache.k,cache.payload))):
            raise ValueError("MMA requires private Qwen3 BF16 pages")
        self.fused = fused
        self.mode = mode
        self.weight = self.features = None
        self.rank = 0
        if mode in ("metric", "utility"):
            self.weight, self.features = routing
            self.rank = self.weight.size(0)
            if (self.rank not in (8, 16, 32, 64)
                    or self.weight.shape != (self.rank, cache.dim)
                    or self.features.shape != (cache.heads * (q.size(0) if self.private else 1), cache.pages, self.rank + 1)
                    or any(t.dtype != torch.float32 or t.device != q.device or not t.is_contiguous()
                           for t in routing)):
                raise ValueError("Invalid metric tensors")
        self.cache, self.q, self.lengths = cache, q.contiguous(), lengths.contiguous()
        self.budget = budget
        self.tolerance = torch.tensor(tolerance, device=q.device, dtype=torch.float32)
        batch, self.hq, d = q.shape
        self.rows = batch * self.hq
        opts = {"device": q.device, "dtype": torch.float32}
        self.o = torch.empty((self.rows, cache.pages, d), **opts)
        self.m = torch.empty((self.rows, cache.pages), **opts)
        self.l = torch.empty_like(self.m)
        self.mass = torch.empty_like(self.m)
        self.queue = torch.empty((self.rows, budget), device=q.device, dtype=torch.int32)
        self.correction = torch.empty((self.rows, budget, d), **opts)
        self.bounds = torch.empty(self.rows, **opts)
        self.counts = torch.empty(self.rows, device=q.device, dtype=torch.int32)
        if fused and not budget:
            self.mass.fill_(float("nan"))
            self.bounds.fill_(float("nan"))
            self.counts.zero_()
        self.weights = torch.empty((self.rows,cache.pages,cache.page_size), **opts) if fused and budget else None
        self.output = torch.empty_like(q, dtype=torch.float32)

    def run(self):
        c, b = self.cache, self.budget
        if self.tensor_core:
            self.compiled = _mma_base[(self.rows // 2, c.pages)](c.key_codes,c.key_scales,c.key_bits,
                self.q, c.k, c.payload, c.offsets, c.ranks, c.decoder, c.mean, self.lengths,
                self.o, self.m, self.l, self.weights, c.codes, c.scales, c.bits, c.pages, c.base_rank, c.max_rank, c.edges, num_warps=8 if c.key_bits<16 or c.base_rank>=32 else 4)
        else:
            _base[(self.rows, c.pages)](
                self.q, c.k, c.payload, c.offsets, c.ranks, c.decoder, c.mean, self.lengths,
                self.o, self.m, self.l, self.weights, self.private, self.hq, c.heads, c.pages, c.page_size, c.dim,
                c.max_rank, c.base_rank, c.dim ** -0.5, num_warps=4)
        if self.fused and not b:
            _finish[(self.rows,)](self.o,self.m,self.l,self.output,c.pages,c.dim,
                                   tr.next_power_of_2(c.pages),num_warps=8)
            return self.output
        _select[(self.rows,)](
            self.m, self.l, c.errors, c.fine_errors, c.ranks, self.mass, self.queue,
            self.bounds, self.counts, self.tolerance, self.q, self.weight, self.features,
            self.mode, self.rank, self.private, self.hq, c.heads, c.pages,
            c.base_rank, c.dim, c.page_size, b, tr.next_power_of_2(c.pages), num_warps=4)
        if self.fused:
            _refine_merge[(self.rows,)](
                self.o,self.mass,self.queue,self.weights,c.payload,c.offsets,c.ranks,c.decoder,
                self.output,self.private,self.hq,c.heads,c.pages,c.page_size,c.dim,c.base_rank,
                c.max_rank,b,tr.next_power_of_2(c.pages),num_warps=8)
            return self.output
        if b:
            _correct[(self.rows, b)](c.key_codes,c.key_scales,c.key_bits,
                self.q, c.k, c.payload, c.offsets, c.ranks, c.decoder, self.lengths,
                self.queue, self.m, self.l, self.correction, c.codes, c.scales, c.bits, self.private, self.hq, c.heads, c.pages,
                c.page_size, c.dim, c.base_rank, c.max_rank, b, c.dim ** -0.5, num_warps=4)
        _merge[(self.rows,)](
            self.o, self.mass, self.queue, self.correction, self.output,
            c.pages, c.dim, b, tr.next_power_of_2(c.pages), num_warps=8)
        return self.output

    def workspace_bytes(self):
        return sum(x.numel() * x.element_size() for x in (
            self.o, self.m, self.l, self.mass, self.queue, self.correction,
            self.bounds, self.counts, self.output, self.tolerance,self.weights) if x is not None)


@tr.jit
def _finish(O, M, L, Output, PAGES: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    p, d = tl.arange(0, BLOCK), tl.arange(0, D)
    idx = row * PAGES + p
    m = tl.load(M + idx, p < PAGES, -1.e30)
    l = tl.load(L + idx, p < PAGES, 0.)
    u = l * tl.exp(m - tl.max(m, 0))
    mass = u / tl.maximum(tl.sum(u, 0), 1.e-20)
    values = tl.load(O + idx[:, None] * D + d[None, :], p[:, None] < PAGES, 0.)
    tl.store(Output + row * D + d, tl.sum(mass[:, None] * values, 0))


@tr.jit
def _refine_merge(O, Mass, Queue, Weights, Payload, Offsets, Ranks, Decoder, Output,
                  PRIVATE: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr,
                  PAGES: tl.constexpr, PAGE: tl.constexpr, D: tl.constexpr,
                  BASE: tl.constexpr, MAXR: tl.constexpr, BUDGET: tl.constexpr,
                  BLOCK: tl.constexpr):
    row = tl.program_id(0)
    kv = (row % HQ) // (HQ // HK)
    seq = row // HQ if PRIVATE else 0
    p, d = tl.arange(0, BLOCK), tl.arange(0, D)
    mass = tl.load(Mass + row * PAGES + p, p < PAGES, 0.)
    values = tl.load(O + (row * PAGES + p[:, None]) * D + d[None, :], p[:, None] < PAGES, 0.)
    out = tl.sum(mass[:, None] * values, 0)
    t, r = tl.arange(0, PAGE), tl.arange(0, MAXR)
    # Every selected page has the same decoder. Combine codes before projection.
    code = tl.full((MAXR,), 0., tl.float32)
    for slot in range(BUDGET):
        page = tl.load(Queue + row * BUDGET + slot)
        if page >= 0:
            idx = (seq * HK + kv) * PAGES + page
            offset, rank = tl.load(Offsets + idx), tl.load(Ranks + idx)
            w = tl.load(Weights + (row * PAGES + page) * PAGE + t)
            z = tl.load(Payload + offset + t[:, None] * rank + r[None, :],
                        (r[None, :] >= BASE) & (r[None, :] < rank), 0.)
            code += tl.load(Mass + row * PAGES + page) * tl.sum(w[:, None] * z.to(tl.float32), 0)
    decoder = tl.load(Decoder + kv * MAXR * D + r[:, None] * D + d[None, :])
    tl.store(Output + row * D + d, out + tl.sum(code[:, None] * decoder, 0))
