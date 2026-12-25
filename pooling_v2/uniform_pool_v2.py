"""Uniform graph pooling in PyTorch. No NumPy dependency.

Default: Xp, Ap, mp = uniform_pool(X, A, pr, mask)
Original layout helper: pass layout=_projection_layout(mask, pr, X.dtype).
Right-padded, variable sizes: Xp, Ap, mp = grouped_pool(X, A, pr, sizes)
where sizes is a list of node counts in original batch order, from collate.

For CPU float32/64, create one sampler for the whole run, e.g.
    with CPUUniform(seed=42, workers=4) as rng:
        for X, A, mask in batches:
            Xp, Ap, mp = uniform_pool(X, A, 0.5, mask, cpu_rng=rng)
The optional sampler has its own random streams. Use rng.get_state() /
rng.set_state(states) alongside PyTorch RNG state for checkpoint replay. Do not reuse the same seed across distributed ranks.
"""
from concurrent.futures import ThreadPoolExecutor
from operator import index
from random import Random

import torch


class CPUUniform:
    """Reusable CPU sampler with a distinct PyTorch generator per chunk.

    Use one instance per training process, from one calling thread. Keep the
    seed, worker count, threshold and sequence of shapes fixed for replay.
    Small tensors use one stream to avoid scheduling overhead.
    """
    def __init__(self, seed=None, workers=4, threshold=131072):
        if workers < 1:
            raise ValueError("workers must be positive")
        self.threshold = threshold
        seeds = Random(seed).sample(range(2**32), workers)
        self.generators = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
        self.executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    @staticmethod
    @torch.inference_mode()
    def _fill(part, bound, generator):
        # The context is thread-local, including when the caller runs inference.
        part.uniform_(-bound, bound, generator=generator)

    def fill(self, out, bound):
        """Fill a fresh contiguous CPU tensor before it enters the autograd graph."""
        if self.executor is None or out.numel() < self.threshold:
            out.uniform_(-bound, bound, generator=self.generators[0])
            return
        parts = out.view(-1).chunk(len(self.generators))
        jobs = [self.executor.submit(self._fill, part, bound, gen)
                for part, gen in zip(parts, self.generators)]
        for job in jobs:
            job.result()

    def get_state(self):
        return [gen.get_state() for gen in self.generators]

    def set_state(self, states):
        if len(states) != len(self.generators):
            raise ValueError("the number of RNG workers must match the checkpoint")
        for gen, state in zip(self.generators, states):
            gen.set_state(state.cpu())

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


def _draw(X, shape, cpu_rng, bound=1.0):
    out = X.new_empty(shape)
    if cpu_rng is None or not X.is_cpu or X.dtype not in (torch.float32, torch.float64):
        return out.uniform_(-bound, bound)
    cpu_rng.fill(out, bound)
    return out


def uniform_pool(X, A, pr, mask=None, *, layout=None, cpu_rng=None, need_adj=True):
    """Dense X[B,N,D], dense A[B,N,N] or sparse block diagonal A[B*N,B*N].

    For each graph the active entries are i.i.d. U(-sqrt(3/p),sqrt(3/p)).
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
        St = _draw(X, (B, N, P), cpu_rng, (3.0 / P) ** 0.5)
    else:
        if layout is None:
            layout = projection_layout(mask, pr, X.dtype)
        p, keep = layout
        P = keep.size(1)
        St = _draw(X, (B, N, P), cpu_rng)
        # Incorporate the cluster mask into the small [B,1,P] scale.
        bound = (3.0 / p.reshape(B, 1, 1)).sqrt()
        scale = bound * keep[:, None, :]
        St.mul_(scale)
        St.mul_(mask[:, :, None])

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
    if len(groups) == 1:
        # Avoid splitting, gathering or copying if there is a single bucket.
        n = max(sizes)
        x = X[:, :n]
        a = A[:, :n, :n] if need_adj else None
        if min(sizes) == n:
            xp, ap = uniform_pool(x, a, pr, cpu_rng=cpu_rng, need_adj=need_adj)
            return xp, ap, torch.ones((B, P), device=device, dtype=torch.bool)
        counts, p = torch.tensor([sizes, widths], device="cpu").to(
            device, non_blocking=True).unbind(0)
        mask = torch.arange(n, device=device)[None, :] < counts[:, None]
        keep = torch.arange(P, device=device)[None, :] < p[:, None]
        return uniform_pool(x, a, pr, mask, layout=(p.to(X.dtype), keep),
                            cpu_rng=cpu_rng, need_adj=need_adj)
    # Build all indices on the host. Transfer once for the entire mini-batch.
    order = [i for ids in groups.values() for i in ids]
    metadata = torch.tensor([sizes, widths, order], dtype=torch.long, device="cpu")
    counts, p, gather = metadata.to(device, non_blocking=True).unbind(0)
    keep = torch.arange(P, device=device)[None, :] < p[:, None]
    out_x = out_a = None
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
            xp, ap = uniform_pool(x, a, pr, cpu_rng=cpu_rng, need_adj=need_adj)
        else:
            mask = torch.arange(n, device=device)[None, :] < select(counts)[:, None]
            layout = select(p).to(X.dtype).view(-1, 1, 1), select(keep[:, :q])
            xp, ap, _ = uniform_pool(x, a, pr, mask, layout=layout,
                                      cpu_rng=cpu_rng, need_adj=need_adj)
        # Allocate at the op output dtype (including autocast). Scatter the
        # valid subblocks in place without a pad/cat/inverse-permute pass.
        if out_x is None:
            out_x = xp.new_zeros((B, P, X.size(2)))
            if need_adj:
                out_a = ap.new_zeros((B, P, P))
        out_x[ix, :q, :] = xp
        if need_adj:
            out_a[ix, :q, :q] = ap

    return out_x, out_a, keep
