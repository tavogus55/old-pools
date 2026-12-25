"""PyTorch-only implicit CountSketch pooling for finite, real PyG-style data.

Drop-in: pooled_x, edge_index, edge_weight, batch = countsketch_pool(
    x, edge_index, pr, q, batch, edge_weight)

backend="auto" uses per-graph accumulation for moderate output sizes,
and a sparse sort/reduce on flat keys otherwise. backend="coo" keeps the original
edge-event order and coalesce operation for sensitive comparisons.
Sampling is fresh on every call. No dense assignment matrix is formed.
"""
import torch


def sample_countsketch_rows(p_node, q):
    """Floyd sampling without replacement, preserving the original draw order."""
    q_node = p_node.clamp(max=q)
    base = p_node - q_node
    valid = torch.arange(q, device=p_node.device)[None, :] < q_node[:, None]
    cols = []
    for k in range(q):
        upper = base + k
        draw = (torch.rand(p_node.numel(), device=p_node.device) * (upper + 1)).long()
        if k:
            # For q=2/4, avoid forming an N-by-k comparison and reducing it.
            if k <= 3:
                dup = draw == cols[0]
                for j in range(1, k):
                    dup.logical_or_(draw == cols[j])
            else:
                dup = (torch.stack(cols, dim=1) == draw[:, None]).any(1)
            draw = torch.where(dup, upper, draw)
        cols.append(draw)
    # Once a column becomes invalid, all later columns of that node are invalid.
    rows = torch.stack(cols, dim=1).masked_fill_(~valid, 0)
    return rows, valid, q_node


def _weights(sign, src, dst, edge_weight):
    """Preserve (weight * sign_src) * sign_dst and avoid an all-ones vector."""
    if sign.size(1) == 1:
        column = sign[:, 0]
        a = column.index_select(0, src)
        b = column.index_select(0, dst)
        return (a if edge_weight is None else edge_weight * a) * b
    a = sign.index_select(0, src)
    b = sign.index_select(0, dst)
    if edge_weight is not None:
        a = edge_weight[:, None] * a
    return (a[:, :, None] * b[:, None, :]).flatten()


def _sorted(rows, sign, src, dst, weight, total):
    """Sparse auto fallback: sort one integer per event, no total^2 allocation."""
    if rows.size(1) == 1:
        ids = rows[:, 0]
        key = ids.index_select(0, src) * total + ids.index_select(0, dst)
    else:
        left = (rows * total).index_select(0, src)
        right = rows.index_select(0, dst)
        key = (left[:, :, None] + right[:, None, :]).flatten()
    w = _weights(sign, src, dst, weight)
    ordered, permutation = key.sort()
    keys, inverse = torch.unique_consecutive(ordered, return_inverse=True)
    summed = w.new_zeros(keys.numel())
    summed.index_add_(0, inverse, w.index_select(0, permutation))
    nz = summed.nonzero().flatten()
    keys = keys.index_select(0, nz)
    r = torch.div(keys, total, rounding_mode="floor")
    return torch.stack((r, keys - r * total)), summed.index_select(0, nz)


def _sparse(rows, sign, valid, src, dst, weight, total):
    """Original COO reduction. Keep only real events before coalescing."""
    q = rows.size(1)
    w = _weights(sign, src, dst, weight)
    if q == 1:
        r = rows[:, 0]
        ij = torch.stack((r.index_select(0, src), r.index_select(0, dst)))
    else:
        u = rows.index_select(0, src)
        v = rows.index_select(0, dst)
        # Stack the two expanded views directly; avoid two masked gathers.
        ij = torch.stack((u[:, :, None].expand(-1, q, q),
                          v[:, None, :].expand(-1, q, q))).reshape(2, -1)
        if valid is not None:
            ok = valid.index_select(0, src)[:, :, None] & valid.index_select(0, dst)[:, None, :]
            idx = ok.flatten().nonzero().flatten()
            ij = ij.index_select(1, idx)
            w = w.index_select(0, idx)
    adj = torch.sparse_coo_tensor(ij, w, (total, total), device=w.device).coalesce()
    idx = adj.values().nonzero().flatten()
    return adj.indices().index_select(1, idx), adj.values().index_select(0, idx)


def _packed(local, rows, sign, src, dst, weight, p, offsets, ends, batch,
            slots, total, equal, chunk_edges):
    """One flattened accumulator per graph. No global total-by-total matrix."""
    q = rows.size(1)
    if equal:
        width = total // p.numel()
        # All blocks have the same width. Use a 2-D view to decode positions.
        lhs = rows * width
        rhs = local
    else:
        # key(u,v) = block_start[g] + local[u] * p[g] + local[v]
        starts = ends - p.square()
        lhs = local * p.index_select(0, batch)[:, None] + starts.index_select(0, batch)[:, None]
        rhs = local
    e = src.numel()
    step = chunk_edges if chunk_edges is not None else max(1, 1_048_576 // (q*q))
    buf = None
    # An empty differentiable weight vector should remain linked to the result.
    for lo in range(0, max(e, 1), step):
        s, t = src[lo:lo+step], dst[lo:lo+step]
        if q == 1:
            keys = lhs[:, 0].index_select(0, s) + rhs[:, 0].index_select(0, t)
        else:
            left = lhs.index_select(0, s)
            right = rhs.index_select(0, t)
            keys = (left[:, :, None] + right[:, None, :]).flatten()
        vals = _weights(sign, s, t, None if weight is None else weight[lo:lo+step])
        if buf is None:
            buf = vals.new_zeros(slots)
        buf.index_add_(0, keys, vals)

    if equal:
        mat = buf.view(total, width)
        rc = mat.nonzero()
        r, c = rc.unbind(1)
        v = buf.index_select(0, r * width + c)
        if p.numel() > 1:
            c = c + (r - r.remainder(width))
        return torch.stack((r, c)), v

    # Sorted slot ids imply sorted graph, source and destination ids.
    nz = buf.nonzero().flatten()
    g = torch.searchsorted(ends, nz, right=True)
    k = nz - starts.index_select(0, g)
    width = p.index_select(0, g)
    r = torch.div(k, width, rounding_mode='floor')
    c = k - r * width
    off = offsets.index_select(0, g)
    return torch.stack((r + off, c + off)), buf.index_select(0, nz)


def countsketch_pool(x, edge_index, pr, q, batch=None, edge_weight=None, *,
                     backend="auto", max_slots=8_388_608, chunk_edges=None):
    """Return X_pool, edge_index_pool, edge_weight_pool, batch_pool.

    x: [N,d] finite floating values. edge_index: [2,E] integer COO.
    batch: [N] nonnegative graph ids (can be unsorted), or None.
    edge_weight: [E] finite real weights, or None for unit weights.
    All inputs must be on the same device. Fractional pr uses the supplied
    implementation's integer-tensor scaling and truncation. q must be >=1.
    For each node, min(p_g,q) distinct buckets get scaled Rademacher signs.

    auto: use packed when there are no cross-graph edges, sum(p_g^2) does
          not exceed max_slots and the scan fits an event-based heuristic.
          Otherwise sort and reduce global flat keys, including cross edges.
    coo:  use sparse coalescing, including cross-graph edges.
    packed: force packed reduction subject to the size and no-cross-edge checks.
    max_slots caps the flat accumulator only (default 32 MiB for FP32).
    chunk_edges bounds temporary packed edge expansion, not saved autograd
    tensors, output size, feature expansion, or either sparse path.

    Zero-valued edges are dropped exactly. A different summation order can
    change near-zero roundoff and hence the returned support. Use 'coo' if
    the edge set must follow the original coalesce operation.
    """
    if x.dim() != 2 or edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError("x must be [N,d] and edge_index must be [2,E]")
    if not 0 < pr <= 1 or not isinstance(q, int) or q < 1:
        raise ValueError("require 0 < pr <= 1 and integer q >= 1")
    if backend not in ("auto", "coo", "packed"):
        raise ValueError("backend must be 'auto', 'coo' or 'packed'")
    if max_slots < 0 or (chunk_edges is not None and chunk_edges < 1):
        raise ValueError("require max_slots >= 0 and positive chunk_edges")
    n, d = x.shape
    if n == 0:
        raise ValueError("x must contain at least one node")
    src, dst = edge_index.long()
    e = src.numel()
    if edge_weight is not None and edge_weight.shape != (e,):
        raise ValueError("edge_weight must be a scalar vector of length E")

    if batch is None:
        # All sizes are host-known for a single graph, even on CUDA.
        total = max(1, int((torch.tensor(n, device="cpu") * pr).long()))
        slots = total * total
        lo = hi = total
        cross = False
        p = torch.full((1,), total, device=x.device, dtype=torch.long)
        p_node = p.expand(n)
        offsets = ends = None
        out_batch = p.new_zeros(total)
    else:
        if batch.shape != (n,):
            raise ValueError("batch must contain one graph id per node")
        batch = batch.long()
        p = (torch.bincount(batch) * pr).long().clamp_min_(1)
        offsets = p.cumsum(0) - p
        ends = p.square().cumsum(0)
        if backend != "coo" and p.numel() > 1 and e:
            cross_graph = (batch.index_select(0, src) != batch.index_select(0, dst)).any()
        else:
            cross_graph = p.new_zeros(())
        # Fetch all data-dependent sizes together, not once per graph.
        total, slots, lo, hi, cross = torch.stack(
            (p.sum(), ends[-1], p.min(), p.max(), cross_graph.long())).tolist()
        p_node = p.index_select(0, batch)
        out_batch = torch.repeat_interleave(p, output_size=total)

    active = min(q, hi)
    if backend == "packed" and (cross or slots > max_slots):
        raise ValueError("packed needs disjoint graphs and sum(p_g**2) <= max_slots")
    packed = backend == "packed" or (
        backend == "auto" and not cross and slots <= max_slots
        and slots <= max(2048, 8 * e * active * active))

    if q == 1:
        local = (torch.rand(n, device=x.device) * p_node).long()[:, None]
        sign = x.new_empty(n).random_(2).mul_(2).sub_(1)[:, None]
        valid = None
    else:
        local, valid, q_node = sample_countsketch_rows(p_node, q)
        sign = x.new_empty((n, q)).random_(2).mul_(2).sub_(1)
        sign *= valid / q_node.to(x.dtype).sqrt()[:, None]
        # Trim only after drawing, so original RNG order is unchanged.
        if active < q:
            local, sign, valid = local[:, :active], sign[:, :active], valid[:, :active]
        if lo >= active:
            valid = None
    rows = local if batch is None else local + offsets.index_select(0, batch)[:, None]

    pooled_x = x.new_zeros((total, d))
    # Invalid entries have zero sign. No materialized expand/reshape of x
    # followed by filtering. A single product creates the index_add source.
    values = x * sign if active == 1 else (x[:, None, :] * sign[:, :, None]).flatten(0, 1)
    pooled_x.index_add_(0, rows.flatten(), values)
    del values
    if packed:
        ij, w = _packed(local, rows, sign, src, dst, edge_weight, p, offsets,
                        ends, batch, slots, total, lo == hi, chunk_edges)
    elif backend == "coo":
        ij, w = _sparse(rows, sign, valid, src, dst, edge_weight, total)
    else:
        ij, w = _sorted(rows, sign, src, dst, edge_weight, total)
    return pooled_x, ij, w, out_batch
