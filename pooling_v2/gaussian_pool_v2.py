"""Gaussian graph pooling. Requires PyTorch, plus NumPy for CPUNormal only.

Default: Xp, Ap, mp = gaussian_pool(X, A, pr, mask)
Original layout helper: pass layout=_projection_layout(mask, pr, X.dtype).
Right-padded, variable sizes: Xp, Ap, mp = grouped_pool(X, A, pr, sizes)
where sizes is a list of node counts in original batch order, from collate.

For CPU float32/64, create one sampler for the whole run, e.g.
    with CPUNormal(seed=42, workers=4) as rng:
        for X, A, mask in batches:
            Xp, Ap, mp = gaussian_pool(X, A, 0.5, mask, cpu_rng=rng)
The optional sampler has its own random streams. Save their states separately
for exact checkpoint replay. Do not reuse the same seed across distributed ranks.
"""
from concurrent.futures import ThreadPoolExecutor
from operator import index

import torch
import torch.nn.functional as F


class CPUNormal:
    """Fill fresh CPU tensors with i.i.d. standard normals, without a data copy.

    Use one instance per training process, from one calling thread. Keep the
    worker count, sequence of shapes and NumPy version fixed for reproducibility.
    Small tensors use one stream to avoid thread-pool scheduling overhead.
    """
    def __init__(self, seed=None, workers=4, threshold=65536):
        import numpy as np
        if workers < 1:
            raise ValueError("workers must be positive")
        self.threshold = threshold
        seeds = np.random.SeedSequence(seed).spawn(workers)
        self.generators = [np.random.default_rng(s) for s in seeds]
        self.executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    def fill(self, out):
        a = out.numpy().reshape(-1)   # fresh contiguous, requires_grad=False
        if self.executor is None or a.size < self.threshold:
            self.generators[0].standard_normal(dtype=a.dtype, out=a)
            return
        stride = (a.size + len(self.generators) - 1) // len(self.generators)
        jobs = []
        for i, gen in enumerate(self.generators):
            part = a[i*stride:(i+1)*stride]
            jobs.append(self.executor.submit(gen.standard_normal, dtype=a.dtype, out=part))
        for job in jobs:
            job.result()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.executor is not None:
            self.executor.shutdown()


def projection_layout(mask, pr, dtype, *, width=None):
    """Default rule: p_i = max(1, round(pr * valid_nodes_i)), ties to even.

    width defaults to max(p_i), a device sync on CUDA. If the exact maximum is
    known at collate time, pass that Python int instead. It must cover every p_i.
    """
    count_dtype = torch.float32 if mask.device.type == "mps" else torch.float64
    p = (mask.sum(1).to(count_dtype) * pr).round().long().clamp_min_(1)
    if width is None:
        width = int(p.max().item())
    keep = torch.arange(width, device=mask.device)[None, :] < p[:, None]
    return p.to(dtype).view(-1, 1, 1), keep


def _draw(X, shape, cpu_rng, std=1.0):
    out = X.new_empty(shape)
    if cpu_rng is None or not X.is_cpu or X.dtype not in (torch.float32, torch.float64):
        return out.normal_(0.0, std)
    cpu_rng.fill(out)
    if std != 1.0:
        out.mul_(std)
    return out


def gaussian_pool(X, A, pr, mask=None, *, layout=None, cpu_rng=None, need_adj=True):
    """Dense X[B,N,D], dense A[B,N,N] or sparse block diagonal A[B*N,B*N].

    mask[B,N] is bool and can contain holes. Optional layout=(p, pooled_mask)
    has one positive p per graph and a bool mask[B,P] on X.device. Omit layout
    to use projection_layout. With need_adj=False the adjacency output is None.
    Padded inputs must be finite. Never cache the random projection across steps.
    """
    B, N, _ = X.shape
    if mask is None:
        if layout is not None:
            raise ValueError("layout requires a node mask")
        P = max(1, round(pr * N))
        St = _draw(X, (B, N, P), cpu_rng, P ** -0.5)
    else:
        if layout is None:
            layout = projection_layout(mask, pr, X.dtype)
        p, keep = layout
        P = keep.size(1)
        St = _draw(X, (B, N, P), cpu_rng)
        # Incorporate the cluster mask into the small [B,1,P] scale.
        scale = p.reshape(B, 1, 1).rsqrt() * keep[:, None, :]
        St.mul_(scale)
        St.masked_fill_(~mask[:, :, None], 0)

    S = St.transpose(1, 2)
    Xp = torch.bmm(S, X)
    Ap = None
    if need_adj:
        if A.layout == torch.strided:
            ASt = torch.bmm(A, St)
        else:
            if A.shape != (B * N, B * N):
                raise ValueError("expected a 2D block diagonal sparse matrix [B*N,B*N]")
            ASt = torch.sparse.mm(A, St.reshape(B * N, P)).reshape(B, N, P)
        Ap = torch.bmm(S, ASt)
    return (Xp, Ap) if mask is None else (Xp, Ap, keep)


def grouped_pool(X, A, pr, sizes, *, cpu_rng=None, need_adj=True):
    """Split one batch by size, crop before gathering, then restore batch order.

    sizes must be CPU integers. Valid nodes of graph i must be exactly the first
    sizes[i] rows. Requires finite dense padded tensors, a nonempty batch and
    the default rounding rule. Returns [B,P,D], [B,P,P] or None, and [B,P].
    The sampling law is preserved. The order of random draws changes.
    """
    if isinstance(sizes, torch.Tensor):
        if not sizes.is_cpu:
            raise ValueError("pass CPU counts from collate to avoid a GPU sync")
        sizes = sizes.tolist()
    sizes = [index(n) for n in sizes]
    B, N, _ = X.shape
    if not sizes or len(sizes) != B or min(sizes) < 0 or max(sizes) > N:
        raise ValueError("expected one count between 0 and N per graph")
    if need_adj and A.layout != torch.strided:
        raise ValueError("grouped_pool requires dense A")
    # Each bucket's largest graph is at most twice the smallest (except 0).
    groups = {}
    for i, n in enumerate(sizes):
        groups.setdefault(max(0, n - 1).bit_length(), []).append(i)
    device = X.device
    widths = [max(1, round(pr * n)) for n in sizes]
    P = max(widths)
    # Build all indices on the host. Transfer once for the entire mini-batch.
    order = [i for ids in groups.values() for i in ids]
    pos = [0] * B
    for j, original in enumerate(order):
        pos[original] = j
    metadata = torch.tensor([sizes, widths, order, pos], dtype=torch.long, device="cpu")
    counts, p, gather, inverse = metadata.to(device, non_blocking=True).unbind(0)
    keep = torch.arange(P, device=device)[None, :] < p[:, None]
    xs, ads = [], []
    offset = 0
    for ids in groups.values():
        n = max(sizes[i] for i in ids)
        q = max(widths[i] for i in ids)
        start = ids[0]
        contiguous = ids[-1] - start + 1 == len(ids)
        ix = gather[offset:offset+len(ids)]
        offset += len(ids)

        def select(t):
            if contiguous:
                return t[start:start+len(ids)]
            return t.index_select(0, ix)

        x = select(X[:, :n])
        a = select(A[:, :n, :n]) if need_adj else None
        if all(sizes[i] == n for i in ids):
            xp, ap = gaussian_pool(x, a, pr, cpu_rng=cpu_rng, need_adj=need_adj)
        else:
            mask = torch.arange(n, device=device)[None, :] < select(counts)[:, None]
            layout = select(p).to(X.dtype).view(-1, 1, 1), select(keep[:, :q])
            xp, ap, _ = gaussian_pool(x, a, pr, mask, layout=layout,
                                      cpu_rng=cpu_rng, need_adj=need_adj)
        gap = P - q
        xs.append(F.pad(xp, (0, 0, 0, gap)) if gap else xp)
        if need_adj:
            ads.append(F.pad(ap, (0, gap, 0, gap)) if gap else ap)

    in_order = order == list(range(B))

    def restore(parts):
        y = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        return y if in_order else y.index_select(0, inverse)

    return restore(xs), restore(ads) if need_adj else None, keep
