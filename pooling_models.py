import math
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch_geometric.nn import (
    DenseGCNConv,
    DenseGraphConv,
    DMoNPooling,
    GCNConv,
    GraphConv,
    ASAPooling,
    PANPooling,
    SAGPooling,
    TopKPooling,
    global_max_pool,
    global_mean_pool,
    dense_diff_pool,
)
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.nn.pool import graclus
from torch_geometric.utils import (
    add_remaining_self_loops,
    add_self_loops,
    dense_to_sparse,
    remove_self_loops,
    subgraph,
    softmax,
    to_dense_adj,
    to_dense_batch,
)
from torch_scatter import scatter, scatter_add, scatter_max, scatter_min
from torch_sparse import SparseTensor, coalesce, transpose

from pooling_adapters import AsymCheegerCutAdapter, ParsPooling, SEPPooling
from pooling_v2.countsketch_pool_v2 import countsketch_pool as countsketch_pool_v2
from pooling_v2.gaussian_pool_v2 import gaussian_pool as gaussian_pool_v2
from pooling_v2.uniform_pool_v2 import uniform_pool as uniform_pool_v2


def make_message_passing_layer(mp_layer, input_dim, output_dim, dense=False):
    """Create the selected sparse or dense message-passing layer."""
    if mp_layer == "gcn":
        convolution = DenseGCNConv if dense else GCNConv
        return convolution(input_dim, output_dim)
    if mp_layer == "graphconv":
        convolution = DenseGraphConv if dense else GraphConv
        return convolution(input_dim, output_dim)
    raise ValueError("mp_layer must be 'gcn' or 'graphconv'")


def batched_random_topk(batch, ratio):
    """Select a uniformly random, rounded-ratio subset from each graph."""
    # Original: p = max(1, int(round(pr * n))). Compute one p per graph
    # on device to avoid a Python loop. Float32 can round differently near ties.
    num_nodes = scatter_add(
        batch.new_ones(batch.size(0)),
        batch,
        dim=0,
    )
    keep = (ratio * num_nodes.to(torch.float)).round().to(torch.long).clamp_min_(1)

    # Difference: rank random scores once for the batch instead of calling
    # randperm per graph. The same seed need not select the same nodes.
    scores = torch.rand(batch.size(0), device=batch.device)
    _, perm = torch.sort(scores, descending=True)
    # This existing sort is not stable: grouping can reorder equal graph IDs,
    # so the selected nodes need not be the highest-scoring ones.
    sorted_batch, batch_order = torch.sort(batch[perm])
    perm = perm[batch_order]

    graph_offsets = torch.cat(
        [num_nodes.new_zeros(1), num_nodes.cumsum(dim=0)[:-1]]
    )
    node_positions = torch.arange(
        batch.size(0), device=batch.device
    ) - graph_offsets[sorted_batch]
    selected = node_positions < keep[sorted_batch]
    return perm[selected]


def node_drop_pool(X, edge_index, pr, batch=None, edge_attr=None):
    """Node dropping graph pooling.

    Uniformly sample nodes without replacement and return their induced
    subgraph. Unlike the original dense A, edge_index and optional edge_attr
    represent a sparse graph or mini-batch. Also return graph IDs, selected
    node indices and unit scores for the shared sparse pooling interface.
    """
    # Number of nodes in the original graph.
    # Difference: n spans the batch for sparse relabeling. The helper below
    # computes the original rounded subset size separately for each graph.
    n = X.size(0)
    if batch is None:
        batch = X.new_zeros(n, dtype=torch.long)

    # Uniformly sample a subset S of p distinct node indices from {0, ..., n - 1}.
    # torch.randperm(n) generates a random permutation of all node indices;
    # taking the first p entries gives sampling without replacement.
    # device=X.device keeps S on the same device as X, avoiding CPU-GPU transfer.
    # Difference: use batched random ranks on batch.device instead of
    # S = torch.randperm(n, device=X.device)[:p] for each graph.
    S = batched_random_topk(batch, pr)

    # X[S] selects the rows of X indexed by S, i.e., X_{S, :}.
    pooled_x = X[S]

    # A[S[:, None], S] selects the principal submatrix A_{S, S}.
    # Here S[:, None] has shape (p, 1), while S has shape (p,).
    # PyTorch broadcasts them to all index pairs (S_i, S_j), producing
    # a dense pooled adjacency matrix of shape (p, p).
    # Difference: filter edges and relabel endpoints in S order to obtain
    # the same induced adjacency without allocating a dense matrix.
    edge_index, edge_attr = subgraph(
        S, edge_index, edge_attr=edge_attr, relabel_nodes=True, num_nodes=n
    )
    return pooled_x, edge_index, edge_attr, batch[S], S, X.new_ones(S.numel())


def _projection_layout(mask, pr, dtype):
    """Compute the original rounded p per graph; pad only for batched products."""
    counts = mask.sum(dim=1)
    sizes = (counts.double() * pr).round().long().clamp_min(1)
    width = int(sizes.max().item())
    pooled_mask = torch.arange(width, device=mask.device) < sizes[:, None]
    return sizes.to(dtype)[:, None, None], pooled_mask


def gaussian_pool(X: torch.Tensor, A: torch.Tensor, pr: float, mask=None):
    """Gaussian node clustering graph pooling for dense, padded batches.

    X is [batch, n, d] and A is [batch, n, n]. Here n includes padding.
    Returns S @ X and S @ A @ S.T, plus the pooled mask when mask is supplied.
    """
    batch_size, n, _ = X.shape

    # Sample St = S.T directly. Entries are i.i.d. N(0, 1/p).
    if mask is None:
        p = max(1, int(round(pr * n)))
        St = X.new_empty(batch_size, n, p).normal_(0.0, p ** -0.5)
    else:
        # Difference: scale standard normal draws by each graph's own p.
        # Zero padded nodes and clusters so neither enters the products.
        p, pooled_mask = _projection_layout(mask, pr, X.dtype)
        St = X.new_empty(batch_size, n, pooled_mask.size(1)).normal_()
        St.mul_(p.rsqrt())
        St.masked_fill_(~mask[:, :, None], 0)
        St.masked_fill_(~pooled_mask[:, None, :], 0)

    # Difference: transpose only the node and cluster axes to keep graphs separate.
    S = St.transpose(1, 2)

    # Compute A @ S.T first:
    # dense A:  O(n^2 p)
    # sparse A: O(nnz(A) p), if A is a PyTorch sparse tensor.
    # Difference: the runner supplies dense batches, so use bmm for all
    # graphs at once instead of the original mm / sparse.mm branches.
    ASt = torch.bmm(A, St)

    # X' = S X, and A' = S A S.T.
    result = torch.bmm(S, X), torch.bmm(S, ASt)
    return result if mask is None else (*result, pooled_mask)


def uniform_pool(X: torch.Tensor, A: torch.Tensor, pr: float, mask=None):
    """Uniform node clustering graph pooling for dense, padded batches.

    X is [batch, n, d] and A is [batch, n, n]. Here n includes padding.
    Returns S @ X and S @ A @ S.T, plus the pooled mask when mask is supplied.
    """
    batch_size, n, _ = X.shape

    # Sample St = S.T directly to avoid explicitly materializing S first.
    # Since S_ij ~ Unif[-sqrt(3/p), sqrt(3/p)], St has shape [n, p] per graph.
    if mask is None:
        p = max(1, int(round(pr * n)))
        bound = (3.0 / p) ** 0.5
        St = X.new_empty(batch_size, n, p).uniform_(-bound, bound)
    else:
        # Difference: scale unit uniform draws by each graph's own bound.
        # Zero padded nodes and clusters so neither enters the products.
        p, pooled_mask = _projection_layout(mask, pr, X.dtype)
        bound = (3.0 / p).sqrt()
        St = X.new_empty(batch_size, n, pooled_mask.size(1)).uniform_(-1, 1)
        St.mul_(bound)
        St.masked_fill_(~mask[:, :, None], 0)
        St.masked_fill_(~pooled_mask[:, None, :], 0)

    # Difference: transpose only the node and cluster axes to keep graphs separate.
    S = St.transpose(1, 2)

    # Compute A @ S.T first:
    # dense A:  O(n^2 p)
    # sparse A: O(nnz(A) p), if A is a PyTorch sparse tensor.
    # Difference: the runner supplies dense batches, so use bmm for all
    # graphs at once instead of the original mm / sparse.mm branches.
    ASt = torch.bmm(A, St)

    # X' = S X, and A' = S A S.T.
    result = torch.bmm(S, X), torch.bmm(S, ASt)
    return result if mask is None else (*result, pooled_mask)


PROJECTION_POOLS = {
    "gaus": gaussian_pool, "unif": uniform_pool,
    "gaus-v2": gaussian_pool_v2, "unif-v2": uniform_pool_v2,
}
COUNT_MODELS = {f"count{q}{suffix}": q for suffix in ("", "-v2") for q in (1, 2, 4)}


def sample_countsketch_rows(p_node, q):
    """Sample distinct local buckets without creating an N-by-P tensor."""
    q_node = p_node.clamp(max=q)
    n = p_node.numel()
    rows = torch.zeros((n, q), dtype=torch.long, device=p_node.device)
    valid = torch.arange(q, device=p_node.device)[None, :] < q_node[:, None]

    # Vectorized Floyd sampling; the loop has only q=1, 2, or 4 iterations.
    for k in range(q):
        upper = p_node - q_node + k
        candidate = (torch.rand(n, device=p_node.device) * (upper + 1)).long()
        if k:
            duplicate = (candidate[:, None] == rows[:, :k]).any(dim=1)
            candidate = torch.where(duplicate, upper, candidate)
        rows[:, k] = torch.where(valid[:, k], candidate, 0)

    return rows, valid, q_node


def countsketch_pool(
    x, edge_index, pr, q, batch=None, edge_weight=None
):
    """Implicit CountSketch pooling for a PyG graph or mini-batch.

    Args:
        x: Node features of shape [N, d].
        edge_index: Sparse COO edge indices of shape [2, E].
        pr: Per-graph pooling ratio; p_g = max(1, floor(pr * n_g)).
        q: Requested nonzeros per assignment column, normally 1, 2, or 4.
        batch: Node-to-graph vector [N]. None means a single graph.
        edge_weight: Optional scalar weights [E]; defaults to one.

    Returns:
        X_pool, edge_index_pool, edge_weight_pool, batch_pool.

    If p_g < q, that graph uses q_g = p_g. Exact bucket sampling costs
    O(N*q^2), feature pooling O(N*q*d), and edge pooling O(E*q^2), plus
    sparse COO coalescing. No dense assignment matrix is materialized.
    """
    if x.dim() != 2 or edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError("x must be [N,d] and edge_index must be [2,E]")
    if not 0.0 < pr <= 1.0 or not isinstance(q, int) or q < 1:
        raise ValueError("require 0 < pr <= 1 and integer q >= 1")

    n, feature_dim = x.shape
    if n == 0:
        raise ValueError("x must contain at least one node")
    if batch is None:
        batch = torch.zeros(n, dtype=torch.long, device=x.device)
    if batch.numel() != n:
        raise ValueError("batch must contain one graph id per node")

    num_graphs = int(batch.max().item()) + 1
    num_nodes_per_graph = torch.bincount(batch, minlength=num_graphs)
    num_clusters_per_graph = (num_nodes_per_graph * pr).long().clamp_min(1)
    pool_ptr = torch.cat(
        (num_clusters_per_graph.new_zeros(1), num_clusters_per_graph.cumsum(0))
    )
    total_clusters = int(pool_ptr[-1].item())

    # Sample graph-local buckets and offset them into the batched cluster space.
    p_node = num_clusters_per_graph[batch]
    if q == 1:
        # Difference: the original uses Floyd sampling for every q. With
        # q=1 the only draw is always valid and the sign scale is one, so
        # sample directly without validity masks or a second tensor axis.
        rows = (torch.rand(n, device=x.device) * p_node).long() + pool_ptr[batch]
        signs = x.new_empty(n).random_(2).mul_(2).sub_(1)
        pooled_x = x.new_zeros((total_clusters, feature_dim))
        pooled_x.index_add_(0, rows, signs[:, None] * x)
    else:
        rows, valid, q_node = sample_countsketch_rows(p_node, q)
        rows = rows + pool_ptr[batch][:, None]

        # Generate the same scaled Rademacher signs used by CountSketch.
        signs = x.new_empty((n, q)).random_(2).mul_(2).sub_(1)
        signs *= valid / q_node.to(x.dtype).sqrt()[:, None]

        # X_pool = S X, using only the nonzeros of S.
        # Difference: replace the original loop of q index_add calls with
        # one index_add_ to reduce dispatch overhead. The changed addition
        # order can cause small floating-point differences.
        keep = valid.reshape(-1)
        pooled_x = x.new_zeros((total_clusters, feature_dim))
        expanded_x = x[:, None, :].expand(-1, q, -1).reshape(-1, feature_dim)
        pooled_x.index_add_(
            0,
            rows.reshape(-1)[keep],
            signs.reshape(-1)[keep, None] * expanded_x[keep],
        )

    src, dst = edge_index
    if edge_weight is None:
        edge_weight = x.new_ones(src.numel())
    if edge_weight.dim() != 1 or edge_weight.numel() != src.numel():
        raise ValueError("edge_weight must be a scalar vector of length E")

    # A_pool = S A S.T.
    # Every stored edge contributes at most q^2 pooled-edge events.
    if q == 1:
        # Difference: one pair per edge needs no q-by-q mask or expansion.
        out_src = rows[src]
        out_dst = rows[dst]
        out_weight = edge_weight * signs[src] * signs[dst]
    else:
        pair = valid[src, :, None] & valid[dst, None, :]
        out_src = rows[src, :, None].expand(-1, q, q)[pair]
        out_dst = rows[dst, None, :].expand(-1, q, q)[pair]
        out_weight = (
            edge_weight[:, None, None]
            * signs[src, :, None]
            * signs[dst, None, :]
        )[pair]

    pooled_adjacency = torch.sparse_coo_tensor(
        torch.stack((out_src, out_dst)),
        out_weight,
        (total_clusters, total_clusters),
        # Difference: specify the feature device rather than infer it from COO inputs.
        device=x.device,
    ).coalesce()
    # Removing exact cancellations preserves the matrix and avoids zero edges.
    nonzero = pooled_adjacency.values() != 0
    pooled_edge_index = pooled_adjacency.indices()[:, nonzero]
    pooled_edge_weight = pooled_adjacency.values()[nonzero]
    pooled_batch = torch.repeat_interleave(
        torch.arange(num_graphs, device=x.device), num_clusters_per_graph
    )

    return pooled_x, pooled_edge_index, pooled_edge_weight, pooled_batch


def maximal_independent_set(edge_index, num_nodes=None):
    """Return a greedy maximal independent set as a boolean node mask."""
    if num_nodes is None:
        num_nodes = int(edge_index.max().item()) + 1 if edge_index.numel() else 0

    row, col = edge_index
    rank = torch.arange(num_nodes, device=edge_index.device)
    mis = torch.zeros(num_nodes, dtype=torch.bool, device=edge_index.device)
    active = mis.clone()
    min_rank = rank.clone()

    while not active.all():
        minimum = torch.full_like(min_rank, num_nodes)
        scatter_min(min_rank[row], col, out=minimum)
        torch.minimum(minimum, min_rank, out=min_rank)
        mis |= rank == min_rank

        active = mis.clone()
        maximum = torch.zeros(
            num_nodes,
            dtype=torch.long,
            device=edge_index.device,
        )
        scatter_max(active[row].to(torch.long), col, out=maximum)
        active |= maximum.bool()

        min_rank = rank.clone()
        min_rank[active] = num_nodes

    return mis


class NDRPPooling(nn.Module):
    """Uniform node-dropping pooling with a sparse induced subgraph."""

    def __init__(self, input_dim: int, ratio: float = 0.5):
        super().__init__()
        self.input_dim = input_dim
        self.ratio = ratio

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        return node_drop_pool(x, edge_index, self.ratio, batch=batch, edge_attr=edge_attr)


class NDRPV3Pooling(nn.Module):
    """Uniform induced subgraphs with a repeatable random stream per evaluation pass."""

    def __init__(self, input_dim, ratio=0.5, *, stream=0):
        super().__init__()
        self.ratio = ratio
        self.eval_seed = (torch.initial_seed() + stream + 1) % (2 ** 64)
        self.generator = None

    def train(self, mode=True):
        self.generator = None
        return super().train(mode)

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        if batch is None:
            batch = edge_index.new_zeros(x.size(0))
        if not self.training and (self.generator is None or self.generator.device != x.device):
            self.generator = torch.Generator(device=x.device).manual_seed(self.eval_seed)

        order = torch.randperm(x.size(0), device=x.device, generator=self.generator)
        groups, positions = batch[order].sort(stable=True)
        counts = torch.bincount(groups)
        keep = (counts.double() * self.ratio).round().long().clamp_min_(1)
        offsets = counts.cumsum(0) - counts
        ranks = torch.arange(x.size(0), device=x.device) - offsets[groups]
        perm = order[positions[ranks < keep[groups]]]

        mapping = batch.new_full((x.size(0),), -1)
        mapping[perm] = torch.arange(perm.numel(), device=x.device)
        endpoints = mapping[edge_index]
        retained = (endpoints[0] >= 0) & (endpoints[1] >= 0)
        if edge_attr is not None:
            edge_attr = edge_attr[retained]
        return x[perm], endpoints[:, retained], edge_attr, batch[perm], perm, x.new_ones(perm.numel())


class NDPPooling(nn.Module):
    """Decimation pooling using a maximal independent set."""

    def __init__(self, input_dim: int, ratio: float = 0.5):
        super().__init__()
        self.input_dim = input_dim
        self.ratio = ratio

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        if batch is None:
            batch = edge_index.new_zeros(x.size(0))

        num_nodes = x.size(0)
        if edge_index.numel() == 0:
            perm = torch.arange(num_nodes, device=x.device)
            return x, edge_index, edge_attr, batch, perm, x.new_ones(num_nodes)

        mis = maximal_independent_set(edge_index, num_nodes=num_nodes)
        graph_count = int(batch.max().item()) + 1
        graph_counts = scatter_add(
            batch.new_ones(num_nodes), batch, dim=0, dim_size=graph_count
        )
        graph_starts = torch.cat([
            graph_counts.new_zeros(1),
            graph_counts.cumsum(dim=0)[:-1],
        ])
        graph_keep = (
            graph_counts.to(torch.float) * self.ratio
        ).long().clamp_min(1)

        selected = mis.nonzero(as_tuple=False).view(-1)
        selected_batch = batch[selected]
        selected_counts = scatter_add(
            selected_batch.new_ones(selected_batch.numel()),
            selected_batch,
            dim=0,
            dim_size=graph_count,
        )
        selected_offsets = selected_counts.cumsum(0) - selected_counts
        selected_rank = (
            torch.arange(selected.numel(), device=x.device)
            - torch.repeat_interleave(selected_offsets, selected_counts)
        )
        perm = selected[
            selected_rank < graph_keep[selected_batch]
        ]

        missing = (selected_counts == 0).nonzero(as_tuple=False).view(-1)
        if missing.numel() > 0:
            missing_counts = graph_keep[missing]
            missing_offsets = missing_counts.cumsum(0) - missing_counts
            missing_rank = (
                torch.arange(missing_counts.sum(), device=x.device)
                - torch.repeat_interleave(missing_offsets, missing_counts)
            )
            fallback = (
                graph_starts[missing].repeat_interleave(missing_counts)
                + missing_rank
            )
            perm = torch.cat([perm, fallback])

        perm = perm[torch.argsort(batch[perm])]
        x = x[perm]
        batch = batch[perm]
        edge_index, edge_attr = subgraph(
            perm,
            edge_index,
            edge_attr=edge_attr,
            relabel_nodes=True,
            num_nodes=num_nodes,
        )
        return x, edge_index, edge_attr, batch, perm, x.new_ones(x.size(0))


class GraclusPooling(nn.Module):
    """Sparse Graclus clustering followed by mean feature aggregation."""

    def __init__(self, input_dim: int, ratio: float = 0.5):
        super().__init__()
        self.input_dim = input_dim
        self.ratio = ratio

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        # Graclus creates a cluster assignment from the sparse graph structure.
        cluster = graclus(edge_index, num_nodes=x.size(0))
        _, cluster = torch.unique(cluster, sorted=True, return_inverse=True)
        num_clusters = int(cluster.max().item()) + 1 if cluster.numel() else 0

        # Mean-pool node features within each Graclus cluster.
        pooled_x = x.new_zeros((num_clusters, x.size(1)))
        pooled_x.index_add_(0, cluster, x)
        cluster_size = scatter_add(
            x.new_ones(x.size(0)), cluster, dim=0, dim_size=num_clusters
        )
        pooled_x = pooled_x / cluster_size.clamp_min(1).unsqueeze(-1)

        # Contract sparse edges according to the cluster assignment and merge
        # duplicate cluster pairs into one sparse edge.
        if edge_index.numel():
            pooled_edges = torch.stack(
                [cluster[edge_index[0]], cluster[edge_index[1]]], dim=0
            )
            pooled_adjacency = torch.sparse_coo_tensor(
                pooled_edges,
                x.new_ones(pooled_edges.size(1)) if edge_attr is None else edge_attr,
                (num_clusters, num_clusters),
                device=x.device,
            ).coalesce()
            pooled_edge_index = pooled_adjacency.indices()
            pooled_edge_weight = None if edge_attr is None else pooled_adjacency.values()
        else:
            pooled_edge_index = edge_index.new_empty((2, 0))
            pooled_edge_weight = None if edge_attr is None else edge_attr.new_empty(0)

        pooled_batch = scatter_min(batch, cluster, dim=0)[0]
        return (
            pooled_x,
            pooled_edge_index,
            pooled_edge_weight,
            pooled_batch,
            None,
            x.new_ones(num_clusters),
        )


class CompatibleASAPooling(ASAPooling):
    """Keep ASAP's attention and selection, with dense per-molecule coarsening."""

    @staticmethod
    def _coarsen(edge_index, edge_weight, scores, batch, perm):
        weights = torch.ones_like(scores) if edge_weight is None else edge_weight
        blocks = to_dense_adj(edge_index, batch, torch.stack((weights, scores), dim=-1))
        adjacency, attention = blocks.unbind(dim=-1)
        counts = torch.bincount(batch, minlength=blocks.size(0))
        starts = counts.cumsum(0) - counts
        selected_batch = batch[perm]
        local_nodes, valid = to_dense_batch(perm - starts[selected_batch], selected_batch)
        columns = local_nodes.unsqueeze(1).expand(-1, attention.size(1), -1)
        assignment = attention.gather(2, columns) * valid.unsqueeze(1)
        pooled = torch.bmm(assignment.transpose(1, 2), torch.bmm(adjacency, assignment))

        retained = valid.sum(dim=1)
        offsets = retained.cumsum(0) - retained
        graph, row, col = pooled.nonzero(as_tuple=True)
        edges = torch.stack((row, col)) + offsets[graph]
        return edges, pooled[graph, row, col]

    def forward(self, x, edge_index, edge_weight=None, batch=None):
        num_nodes = x.size(0)
        edge_index, edge_weight = add_remaining_self_loops(
            edge_index, edge_weight, fill_value=1., num_nodes=num_nodes
        )
        if batch is None:
            batch = edge_index.new_zeros(num_nodes)
        if x.dim() == 1:
            x = x.unsqueeze(-1)

        embedding = x
        if self.gnn_intra_cluster is not None:
            embedding = self.gnn_intra_cluster(x, edge_index, edge_weight=edge_weight)
        source, target = edge_index
        neighbors = embedding[source]
        query = self.lin(scatter(neighbors, target, dim=0, dim_size=num_nodes, reduce="max"))
        logits = self.att(torch.cat([query[target], neighbors], dim=-1)).view(-1)
        scores = softmax(F.leaky_relu(logits, self.negative_slope), target, num_nodes=num_nodes)
        scores = F.dropout(scores, p=self.dropout, training=self.training)
        clusters = scatter(x[source] * scores.unsqueeze(-1), target, dim=0,
                           dim_size=num_nodes, reduce="sum")
        fitness = self.gnn_score(clusters, edge_index).sigmoid().view(-1)
        legacy_selection = not hasattr(self, "select")
        if legacy_selection:
            from torch_geometric.nn.pool.topk_pool import topk

            perm = topk(fitness, self.ratio, batch)
        else:
            perm = self.select(fitness, batch).node_index

        pooled_edge_index, pooled_weight = self._coarsen(
            edge_index, edge_weight, scores, batch, perm
        )
        if edge_weight is None and not legacy_selection:
            pooled_weight = None
        if not self.add_self_loops or legacy_selection:
            pooled_edge_index, pooled_weight = remove_self_loops(pooled_edge_index, pooled_weight)
        if self.add_self_loops:
            pooled_edge_index, pooled_weight = add_remaining_self_loops(
                pooled_edge_index, pooled_weight, num_nodes=perm.numel()
            )
        pooled_features = clusters[perm] * fitness[perm].unsqueeze(-1)
        return pooled_features, pooled_edge_index, pooled_weight, batch[perm], perm


class ASAPoolingAdapter(nn.Module):
    """Adapt PyG ASAPooling's five-value output to the sparse model interface."""

    def __init__(self, input_dim: int, ratio: float, mp_layer: str, *, dataset_name=None):
        super().__init__()
        message_passing = GCNConv if mp_layer == "gcn" else GraphConv
        pooling_class = CompatibleASAPooling if dataset_name == "QM7b" else ASAPooling
        self.pool = pooling_class(
            input_dim,
            ratio=ratio,
            GNN=message_passing,
        )

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        x, edge_index, edge_weight, batch, perm = self.pool(
            x, edge_index, edge_weight=edge_attr, batch=batch
        )
        return x, edge_index, edge_weight, batch, perm, x.new_ones(x.size(0))


class PANPoolingAdapter(nn.Module):
    """Adapt PANPooling's SparseTensor input to the sparse model interface."""

    def __init__(self, input_dim: int, ratio: float):
        super().__init__()
        self.pool = PANPooling(input_dim, ratio=ratio)

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        # PANPooling expects a SparseTensor with explicit unit edge weights.
        edge_weight = x.new_ones(edge_index.size(1)) if edge_attr is None else edge_attr
        adjacency = SparseTensor(
            row=edge_index[0],
            col=edge_index[1],
            value=edge_weight,
            sparse_sizes=(x.size(0), x.size(0)),
        )
        return self.pool(x, adjacency, batch=batch)


class CoPoolingGraphAttention(nn.Module):
    """Graph-attention scorer copied from the benchmark-paper CoPooling code."""

    def __init__(self, num_in_features, num_out_features, num_of_heads=1):
        super().__init__()
        self.num_of_heads = num_of_heads
        self.num_out_features = num_out_features
        self.linear_proj = nn.Linear(
            num_in_features, num_of_heads * num_out_features, bias=False
        )
        self.scoring_fn_target = Parameter(
            torch.Tensor(1, num_of_heads, num_out_features)
        )
        self.scoring_fn_source = Parameter(
            torch.Tensor(1, num_of_heads, num_out_features)
        )
        self.init_params()

    def init_params(self):
        nn.init.xavier_uniform_(self.linear_proj.weight)
        nn.init.xavier_uniform_(self.scoring_fn_target)
        nn.init.xavier_uniform_(self.scoring_fn_source)

    def forward(self, x, edge_index):
        projected = self.linear_proj(x).view(
            -1, self.num_of_heads, self.num_out_features
        )
        source = (projected * self.scoring_fn_source).sum(dim=-1)
        target = (projected * self.scoring_fn_target).sum(dim=-1)
        source = source.index_select(0, edge_index[0])
        target = target.index_select(0, edge_index[1])
        return torch.sigmoid(source + target)


class CoPoolingGPRProp(MessagePassing):
    """GPR propagation copied from the benchmark-paper CoPooling code."""

    def __init__(self, K, alpha, Init, Gamma=None):
        super().__init__(aggr="add")
        self.K = K
        self.alpha = alpha
        if Init == "Random":
            bound = np.sqrt(3 / (K + 1))
            temp = np.random.uniform(-bound, bound, K + 1)
            temp = temp / np.sum(np.abs(temp))
        elif Init == "PPR":
            temp = alpha * (1 - alpha) ** np.arange(K + 1)
            temp[-1] = (1 - alpha) ** K
        elif Init == "NPPR":
            temp = alpha ** np.arange(K + 1)
            temp = temp / np.sum(np.abs(temp))
        elif Init == "WS":
            temp = Gamma
        elif Init == "SGC":
            temp = np.zeros(K + 1)
            temp[-1] = 1.0
        else:
            raise ValueError("Unsupported CoPooling initialization")
        self.temp = Parameter(torch.tensor(temp, dtype=torch.float))

    def reset_parameters(self):
        with torch.no_grad():
            self.temp.zero_()
            for k in range(self.K + 1):
                self.temp[k] = self.alpha * (1 - self.alpha) ** k
            self.temp[-1] = (1 - self.alpha) ** self.K

    def forward(self, x, edge_index, edge_weight=None):
        edge_index, norm = gcn_norm(
            edge_index, edge_weight, num_nodes=x.size(0), dtype=x.dtype
        )
        hidden = x * self.temp[0]
        for k in range(self.K):
            x = self.propagate(edge_index, x=x, norm=norm)
            hidden = hidden + self.temp[k + 1] * x
        return hidden

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


class CoPoolingInformationScore(MessagePassing):
    """Node-information score copied from the benchmark-paper code."""

    def __init__(self):
        super().__init__(aggr="add")

    def forward(self, x, edge_index, edge_weight):
        if edge_weight is None:
            edge_weight = x.new_ones(edge_index.size(1))
        edge_index, edge_weight = add_remaining_self_loops(
            edge_index, edge_weight, 0, x.size(0)
        )
        row, col = edge_index
        degree = scatter_add(edge_weight, col, dim=0, dim_size=x.size(0))
        epsilon = max(EPS, torch.finfo(x.dtype).tiny)
        degree_inv_sqrt = degree.clamp_min(epsilon).rsqrt()
        expanded_degree = x.new_zeros(edge_weight.size(0))
        expanded_degree[-x.size(0):] = 1
        norm = expanded_degree - (
            degree_inv_sqrt[row] * edge_weight * degree_inv_sqrt[col]
        )
        return self.propagate(edge_index, x=x, norm=norm)

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


def copooling_cumsum(x):
    return torch.cat([x.new_zeros(1), x.cumsum(dim=0)])


def copooling_topk(x, ratio, batch):
    """Paper top-k selection, adapted to the current batched pipeline."""
    num_nodes = scatter(batch.new_ones(x.size(0)), batch, reduce="sum")
    k = (float(ratio) * num_nodes.to(x.dtype)).ceil().long().clamp_min(1)
    x, x_perm = torch.sort(x.view(-1), descending=True)
    sorted_batch = batch[x_perm]
    sorted_batch, batch_perm = torch.sort(
        sorted_batch, descending=False, stable=True
    )
    arange = torch.arange(x.size(0), device=x.device)
    positions = arange - copooling_cumsum(num_nodes)[sorted_batch]
    return x_perm[batch_perm[positions < k[sorted_batch]]]


def copooling_filter_adj(edge_index, edge_attr, perm, num_nodes):
    mapping = perm.new_full((num_nodes,), -1)
    mapping[perm] = torch.arange(perm.numel(), device=perm.device)
    row, col = edge_index
    row, col = mapping[row], mapping[col]
    keep = (row >= 0) & (col >= 0)
    if edge_attr is not None:
        edge_attr = edge_attr[keep]
    return torch.stack([row[keep], col[keep]]), edge_attr


class CoPoolingAdapter(nn.Module):
    """Paper CoPooling adapted to old-pools' common sparse-pool interface."""

    def __init__(self, input_dim, ratio=0.5, mp_layer="graphconv"):
        super().__init__()
        self.ratio = ratio
        self.edge_ratio = 0.6
        # Researcher-requested COP default: propagation depth k=2.
        self.prop = CoPoolingGPRProp(2, 0.1, "Random", 1.0)
        self.graph_attention = CoPoolingGraphAttention(input_dim, 32, 1)
        self.information_score = CoPoolingInformationScore()
        self.weight = Parameter(torch.Tensor(2 * input_dim, input_dim))
        self.bias = Parameter(torch.Tensor(input_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
        self.prop.reset_parameters()
        self.graph_attention.init_params()

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        if batch is None:
            batch = edge_index.new_zeros(x.size(0))
        num_nodes = x.size(0)

        # Paper step: propagate node features before calculating edge attention.
        x_cut = self.prop(x, edge_index, edge_attr)

        # Paper step: calculate one attention value for every input edge.
        attention = self.graph_attention(x_cut, edge_index).sum(dim=1)

        # Paper step: add self-loops, symmetrize, and average duplicate edges.
        edge_index, attention = add_self_loops(
            edge_index, attention, 1.0, num_nodes
        )
        reverse_edge_index, reverse_attention = transpose(
            edge_index, attention, num_nodes, num_nodes
        )
        edge_index, attention = coalesce(
            torch.cat([edge_index, reverse_edge_index], dim=1),
            torch.cat([attention, reverse_attention]),
            num_nodes,
            num_nodes,
            "mean",
        )

        # Paper step: retain the top edge_ratio percentile using NumPy percentile.
        cut_value = np.percentile(
            attention.detach().cpu().numpy(),
            int(100 * (1 - self.edge_ratio)),
        )
        attention = attention * (attention >= cut_value)
        keep_edges = attention > 0
        cut_edge_index = edge_index[:, keep_edges]
        cut_edge_attr = attention[keep_edges]

        # Paper step: score nodes and select the pooling ratio per graph.
        node_score = self.information_score(
            x, cut_edge_index, cut_edge_attr
        ).abs().sum(dim=1)
        perm = copooling_topk(node_score, self.ratio, batch)
        pooled_x = x[perm]
        pooled_batch = batch[perm]
        pooled_edge_index, pooled_edge_attr = copooling_filter_adj(
            cut_edge_index, cut_edge_attr, perm, num_nodes
        )

        # Paper step: apply the attention-based feature update after pooling.
        attention_dense = to_dense_adj(
            cut_edge_index,
            edge_attr=cut_edge_attr,
            max_num_nodes=num_nodes,
        ).squeeze(0)
        pooled_x = F.relu(
            torch.cat([pooled_x, attention_dense[perm] @ x], dim=1)
            @ self.weight
            + self.bias
        )
        return (
            pooled_x,
            pooled_edge_index,
            pooled_edge_attr,
            pooled_batch,
            perm,
            pooled_x.new_ones(pooled_x.size(0)),
        )


class CGIPool(nn.Module):
    """CGI pooling from the benchmark paper, adapted to six outputs."""

    def __init__(self, in_channels, ratio=0.5, non_lin=torch.tanh):
        super().__init__()
        self.ratio = ratio
        self.non_lin = non_lin
        self.transform = GraphConv(in_channels, in_channels)
        self.pp_conv = GraphConv(in_channels, in_channels)
        self.np_conv = GraphConv(in_channels, in_channels)
        self.positive_pooling = GraphConv(in_channels, 1)
        self.negative_pooling = GraphConv(in_channels, 1)

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)
        x_transform = F.leaky_relu(self.transform(x, edge_index, edge_attr), 0.2)
        x_tp = F.leaky_relu(self.pp_conv(x, edge_index, edge_attr), 0.2)
        x_tn = F.leaky_relu(self.np_conv(x, edge_index, edge_attr), 0.2)
        score_positive = self.positive_pooling(x_tp, edge_index, edge_attr).view(-1)
        score_negative = self.negative_pooling(x_tn, edge_index, edge_attr).view(-1)
        positive = copooling_topk(score_positive, 1, batch)
        negative = copooling_topk(score_negative, 1, batch)
        # The paper uses positive/negative graph readouts for CGI's auxiliary
        # discriminator; the classifier path uses their score difference.
        score = score_positive - score_negative
        perm = copooling_topk(score, self.ratio, batch)
        pooled_x = x_transform[perm] * self.non_lin(score[perm]).view(-1, 1)
        pooled_edge_index, pooled_edge_attr = subgraph(
            perm,
            edge_index,
            edge_attr=edge_attr,
            relabel_nodes=True,
            num_nodes=x.size(0),
        )
        return pooled_x, pooled_edge_index, pooled_edge_attr, batch[perm], perm, pooled_x.new_ones(pooled_x.size(0))


def kmis_cluster(edge_index, k=1, permutation=None, num_nodes=None):
    """Benchmark-paper k-MIS clustering for sparse COO graphs."""
    if num_nodes is None:
        num_nodes = int(edge_index.max().item()) + 1 if edge_index.numel() else 0
    row, col = edge_index
    if permutation is None:
        rank = torch.arange(num_nodes, device=edge_index.device)
    else:
        rank = torch.zeros_like(permutation)
        rank[permutation] = torch.arange(num_nodes, device=edge_index.device)
    mis = torch.zeros(num_nodes, dtype=torch.bool, device=edge_index.device)
    active = mis.clone()
    while not active.all():
        min_rank = rank.clone()
        min_rank[active] = num_nodes
        for _ in range(k):
            minimum = torch.full_like(min_rank, num_nodes)
            scatter_min(min_rank[row], col, out=minimum)
            torch.minimum(minimum, min_rank, out=min_rank)
        mis |= rank == min_rank
        active = mis.clone()
        for _ in range(k):
            maximum = torch.zeros(num_nodes, dtype=torch.long, device=edge_index.device)
            scatter_max(active[row].long(), col, out=maximum)
            active |= maximum.bool()
    min_rank = torch.full((num_nodes,), num_nodes, dtype=torch.long, device=edge_index.device)
    min_rank[mis] = rank[mis]
    for _ in range(k):
        minimum = torch.full_like(min_rank, num_nodes)
        scatter_min(min_rank[row], col, out=minimum)
        torch.minimum(minimum, min_rank, out=min_rank)
    _, cluster = torch.unique(min_rank, return_inverse=True)
    mis_indices = mis.nonzero(as_tuple=False).view(-1)
    mis_order = torch.argsort(rank[mis])
    return mis, mis_order[cluster]


class KMISPool(nn.Module):
    """KMIS pooling from the benchmark paper, with its linear scorer."""

    def __init__(self, in_channels, k=3):
        super().__init__()
        self.k = k
        self.lin = nn.Linear(in_channels, 1)

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)
        score = self.lin(x).sigmoid().view(-1)
        updated_score = score.clone()
        row, col = edge_index
        for _ in range(self.k):
            scatter_add(updated_score[row], col, out=updated_score)
        updated_score = score / updated_score
        permutation = torch.argsort(updated_score, descending=True)
        mis, cluster = kmis_cluster(edge_index, self.k, permutation, x.size(0))
        num_clusters = int(mis.sum().item())
        pooled_edges = torch.stack([cluster[row], cluster[col]], dim=0)
        pooled_adjacency = torch.sparse_coo_tensor(
            pooled_edges,
            x.new_ones(pooled_edges.size(1)) if edge_attr is None else edge_attr,
            (num_clusters, num_clusters),
        ).coalesce()
        pooled_edges = pooled_adjacency.indices()
        keep = pooled_edges[0] != pooled_edges[1]
        pooled_edges = pooled_edges[:, keep]
        pooled_x = x[mis] * score[mis].view(-1, 1)
        pooled_batch = batch[mis]
        pooled_weights = None if edge_attr is None else pooled_adjacency.values()[keep]
        return pooled_x, pooled_edges, pooled_weights, pooled_batch, mis, cluster


class GSAPool(nn.Module):
    """GSAPool from the benchmark paper, adapted to the shared interface."""

    def __init__(self, in_channels, pooling_ratio=0.5, alpha=0.4):
        super().__init__()
        self.ratio = pooling_ratio
        self.alpha = alpha
        self.sbtl_layer = GCNConv(in_channels, 1)
        self.fbtl_layer = nn.Linear(in_channels, 1)

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)
        score_s = self.sbtl_layer(x, edge_index, edge_attr).view(-1)
        score_f = self.fbtl_layer(x).view(-1)
        score = torch.tanh(score_s * self.alpha + score_f * (1 - self.alpha))
        perm = copooling_topk(score, self.ratio, batch)
        pooled_x = x[perm] * score[perm].view(-1, 1)
        pooled_edge_index, pooled_edge_attr = subgraph(
            perm, edge_index, edge_attr=edge_attr, relabel_nodes=True,
            num_nodes=x.size(0)
        )
        return pooled_x, pooled_edge_index, pooled_edge_attr, batch[perm], perm, x[perm]


class HGPSLPool(nn.Module):
    """HGPSL pooling from the benchmark paper (default non-sampled path)."""

    def __init__(self, in_channels, ratio=0.5, lamb=1.0, negative_slop=0.2):
        super().__init__()
        self.ratio = ratio
        self.lamb = lamb
        self.negative_slop = negative_slop
        self.att = Parameter(torch.Tensor(1, 2 * in_channels))
        nn.init.xavier_uniform_(self.att)
        self.information_score = CoPoolingInformationScore()

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)
        score = self.information_score(
            x, edge_index,
            x.new_ones(edge_index.size(1)) if edge_attr is None else edge_attr,
        ).abs().sum(dim=1)
        perm = copooling_topk(score, self.ratio, batch)
        pooled_x = x[perm]
        pooled_batch = batch[perm]
        induced_edge_index, induced_edge_attr = subgraph(
            perm, edge_index, edge_attr=edge_attr, relabel_nodes=True,
            num_nodes=x.size(0)
        )

        # Paper step: construct the learned link structure and normalize it.
        num_nodes = pooled_x.size(0)
        row, col = induced_edge_index
        if induced_edge_attr is None:
            induced_edge_attr = pooled_x.new_ones(row.size(0))
        graph_counts = scatter_add(
            pooled_batch.new_ones(num_nodes), pooled_batch, dim=0
        )
        graph_starts = torch.cat(
            [graph_counts.new_zeros(1), graph_counts.cumsum(0)[:-1]]
        )
        # HGPSL's default benchmark path creates a complete block per graph.
        dense_adj = pooled_x.new_zeros((num_nodes, num_nodes))
        for start, end in zip(graph_starts, graph_counts.cumsum(0)):
            dense_adj[start:end, start:end] = 1.0
        full_edge_index, _ = dense_to_sparse(dense_adj)
        full_row, full_col = full_edge_index
        weights = (
            torch.cat([pooled_x[full_row], pooled_x[full_col]], dim=1) * self.att
        ).sum(dim=-1)
        weights = F.leaky_relu(weights, self.negative_slop)
        dense_adj[full_row, full_col] = weights
        induced_row, induced_col = induced_edge_index
        dense_adj[induced_col, induced_row] += induced_edge_attr * self.lamb
        weights = dense_adj[full_row, full_col]
        normalized = softmax(weights, full_row, num_nodes=num_nodes)
        return pooled_x, full_edge_index.flip(0), normalized, pooled_batch, perm, pooled_x.new_ones(num_nodes)


class SparsePooling(nn.Module):
    """Shared weighted message-passing backbone with two sparse pooling stages."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        model: str = "topk",
        hidden: int = 32,
        pratio: float = 0.5,
        dropout: float = 0.5,
        mp_layer: str = "graphconv",
        output_dim=None,
        *,
        dataset_name=None,
    ):
        super().__init__()

        if model not in {
            "sag", "topk", "ndrp", "ndrp-v3", "ndp", "graclus", "asapool", "pan", "cop",
            "cgi", "kmis", "gsap", "hgpsl", "pars", "sep"
        }:
            raise ValueError(
                "model must be one of 'sag', 'topk', 'ndrp', 'ndrp-v3', 'ndp', "
                "'graclus', 'asapool', 'pan', 'cop', 'cgi', 'kmis', 'gsap', 'hgpsl', 'pars', or 'sep'"
            )

        self.conv1 = make_message_passing_layer(mp_layer, input_dim, hidden)
        self.conv2 = make_message_passing_layer(mp_layer, hidden, hidden)
        self.conv3 = make_message_passing_layer(mp_layer, hidden, hidden)

        if model == "sag":
            pooling_layer = SAGPooling
        elif model == "topk":
            pooling_layer = TopKPooling
        elif model == "ndrp":
            pooling_layer = NDRPPooling
        elif model == "ndrp-v3":
            pooling_layer = NDRPV3Pooling
        elif model == "graclus":
            pooling_layer = GraclusPooling
        elif model == "asapool":
            pooling_layer = lambda channels, ratio: ASAPoolingAdapter(
                channels,
                ratio,
                mp_layer,
                dataset_name=dataset_name,
            )
        elif model == "pan":
            pooling_layer = PANPoolingAdapter
        elif model == "cop":
            pooling_layer = lambda channels, ratio: CoPoolingAdapter(
                channels, ratio, mp_layer
            )
        elif model == "cgi":
            pooling_layer = CGIPool
        elif model == "kmis":
            # Researcher-requested KMIS default: K=3.
            pooling_layer = lambda channels, ratio: KMISPool(channels, k=3)
        elif model == "gsap":
            pooling_layer = lambda channels, ratio: GSAPool(
                channels, pooling_ratio=ratio, alpha=0.4
            )
        elif model == "hgpsl":
            pooling_layer = lambda channels, ratio: HGPSLPool(
                channels, ratio=ratio
            )
        elif model == "sep":
            pooling_layer = SEPPooling
        elif model == "pars":
            pooling_layer = lambda channels, ratio: ParsPooling(
                channels, ratio=ratio, dropout=dropout
            )
        else:
            pooling_layer = NDPPooling
        self.pool1 = pooling_layer(hidden, ratio=pratio)
        self.pool2 = (NDRPV3Pooling(hidden, ratio=pratio, stream=1)
                      if model == "ndrp-v3" else pooling_layer(hidden, ratio=pratio))

        self.model = model
        self.mp_layer = mp_layer
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(
            2 * hidden, num_classes if output_dim is None else output_dim
        )
        self.last_pool_time = 0.0
        self._pool_events = []
        self._pool_cpu_time = 0.0

    def _timed_pool(self, pool, x, edge_index, batch, edge_weight=None, **kwargs):
        if x.is_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            result = pool(x, edge_index, edge_attr=edge_weight, batch=batch, **kwargs)
            end_event.record()
            self._pool_events.append((start_event, end_event))
            return result

        pool_start = time.perf_counter()
        result = pool(x, edge_index, edge_attr=edge_weight, batch=batch, **kwargs)
        self._pool_cpu_time += time.perf_counter() - pool_start
        return result

    def finish_pool_timing(self):
        """Resolve asynchronous CUDA pool timings for the current window."""
        if self._pool_events:
            torch.cuda.synchronize()
            self.last_pool_time = sum(
                start.elapsed_time(end) / 1000.0
                for start, end in self._pool_events
            )
            self._pool_events.clear()
        else:
            self.last_pool_time = self._pool_cpu_time
        self._pool_cpu_time = 0.0

    def reset_pool_timing(self):
        """Start a new pooling-timing measurement window."""
        self._pool_events.clear()
        self._pool_cpu_time = 0.0
        self.last_pool_time = 0.0

    def forward(self, x, edge_index, batch, edge_weight=None, pool_assignments=None):
        if self.model == "sep" and pool_assignments is None:
            raise ValueError("SEP requires prepare_sep_dataset before batching")
        # GCNConv: input_dim -> 32
        x = self.conv1(x, edge_index, edge_weight)

        # ReLU
        x = x.relu()

        # Dropout
        x = self.dropout(x)

        # Pooling: ratio = 0.5
        x, edge_index, edge_weight, batch, _, _ = self._timed_pool(
            self.pool1, x, edge_index, batch, edge_weight,
            **({"assignment": pool_assignments[0]} if self.model == "sep" else {}),
        )

        # GCNConv: 32 -> 32
        x = self.conv2(x, edge_index, edge_weight)

        # ReLU
        x = x.relu()

        # Dropout
        x = self.dropout(x)

        # Pooling: ratio = 0.5
        x, edge_index, edge_weight, batch, _, _ = self._timed_pool(
            self.pool2, x, edge_index, batch, edge_weight,
            **({"assignment": pool_assignments[1]} if self.model == "sep" else {}),
        )

        # GCNConv: 32 -> 32
        x = self.conv3(x, edge_index, edge_weight)

        # ReLU
        x = x.relu()

        # Dropout
        x = self.dropout(x)

        # Readout: element-wise mean
        mean = global_mean_pool(x, batch)

        # Readout: element-wise max
        maximum = global_max_pool(x, batch)

        graph_representation = torch.cat([mean, maximum], dim=1)

        # Linear output layer
        return self.classifier(graph_representation)


sparse_pooling = SparsePooling


class SignedGCNConv(GCNConv):
    """Normalize by absolute weighted degree while preserving message signs."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            in_channels, out_channels, normalize=False, add_self_loops=False
        )

    def forward(self, x, edge_index, edge_weight):
        edge_index, edge_weight = add_self_loops(
            edge_index, edge_weight, fill_value=1.0, num_nodes=x.size(0)
        )
        src, dst = edge_index
        degree = scatter_add(edge_weight.abs(), dst, dim=0, dim_size=x.size(0))
        inv_sqrt = degree.rsqrt()
        normalized_weight = inv_sqrt[src] * edge_weight * inv_sqrt[dst]
        return super().forward(x, edge_index, normalized_weight)


class SignedDenseGCNConv(DenseGCNConv):
    """Dense signed GCN for adj[source, destination], with a separate unit loop."""

    def forward(self, x, adj, mask=None, add_loop=True):
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if adj.dim() == 2:
            adj = adj.unsqueeze(0)
        if mask is not None:
            valid = mask.reshape(-1, x.size(1), 1).bool()
            adj = adj.masked_fill(~valid | ~valid.transpose(1, 2), 0)

        degree = adj.abs().sum(dim=1)
        loop = (2.0 if self.improved else 1.0) if add_loop else 0.0
        degree = degree + loop
        scale = degree.masked_fill(degree == 0, 1).rsqrt().unsqueeze(-1)
        features = self.lin(x) * scale
        out = (adj.transpose(1, 2) @ features + loop * features) * scale
        if self.bias is not None:
            out = out + self.bias
        if mask is not None:
            out = out.masked_fill(~valid, 0)
        return out


class CountSketchPooling(nn.Module):
    """Three-GCN classifier using sparse CountSketch pooling stages."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        q: int,
        hidden: int = 32,
        pratio: float = 0.5,
        dropout: float = 0.2,
        mp_layer: str = "graphconv",
        output_dim=None,
        v2: bool = False,
    ):
        super().__init__()
        if q not in {1, 2, 4}:
            raise ValueError("CountSketch q must be 1, 2, or 4")

        self.q = q
        self.pool = countsketch_pool_v2 if v2 else countsketch_pool
        self.pratio = pratio
        self.mp_layer = mp_layer
        self.conv1 = make_message_passing_layer(mp_layer, input_dim, hidden)
        pooled_conv = SignedGCNConv if mp_layer == "gcn" else GraphConv
        self.conv2 = pooled_conv(hidden, hidden)
        self.conv3 = pooled_conv(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(
            2 * hidden, num_classes if output_dim is None else output_dim
        )
        self.last_pool_time = 0.0
        self._pool_events = []
        self._pool_cpu_time = 0.0

    def _timed_pool(self, x, edge_index, edge_weight, batch):
        if x.is_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            result = self.pool(
                x,
                edge_index,
                self.pratio,
                self.q,
                batch=batch,
                edge_weight=edge_weight,
            )
            end_event.record()
            self._pool_events.append((start_event, end_event))
            return result

        pool_start = time.perf_counter()
        result = self.pool(
            x,
            edge_index,
            self.pratio,
            self.q,
            batch=batch,
            edge_weight=edge_weight,
        )
        self._pool_cpu_time += time.perf_counter() - pool_start
        return result

    def finish_pool_timing(self):
        """Resolve asynchronous CUDA pool timings for the current window."""
        if self._pool_events:
            torch.cuda.synchronize()
            self.last_pool_time = sum(
                start.elapsed_time(end) / 1000.0
                for start, end in self._pool_events
            )
            self._pool_events.clear()
        else:
            self.last_pool_time = self._pool_cpu_time
        self._pool_cpu_time = 0.0

    def reset_pool_timing(self):
        """Start a new pooling-timing measurement window."""
        self._pool_events.clear()
        self._pool_cpu_time = 0.0
        self.last_pool_time = 0.0

    def forward(self, x, edge_index, batch, edge_weight=None):
        # Selected message-passing layer: input_dim -> hidden.
        x = self.conv1(x, edge_index, edge_weight)
        # ReLU.
        x = x.relu()
        # Dropout.
        x = self.dropout(x)
        # Pooling: ratio = pratio.
        x, edge_index, edge_weight, batch = self._timed_pool(
            x, edge_index, edge_weight, batch
        )

        # Selected message-passing layer: hidden -> hidden.
        x = self.conv2(x, edge_index, edge_weight)
        # ReLU.
        x = x.relu()
        # Dropout.
        x = self.dropout(x)
        # Pooling: ratio = pratio.
        x, edge_index, edge_weight, batch = self._timed_pool(
            x, edge_index, edge_weight, batch
        )

        # Selected message-passing layer: hidden -> hidden.
        x = self.conv3(x, edge_index, edge_weight)
        # ReLU.
        x = x.relu()
        # Dropout.
        x = self.dropout(x)
        # Readout: element-wise mean.
        mean = global_mean_pool(x, batch)
        # Readout: element-wise max.
        maximum = global_max_pool(x, batch)
        # 2 * hidden-dimensional graph representation.
        graph_representation = torch.cat([mean, maximum], dim=1)
        # Linear output layer.
        return self.classifier(graph_representation)


EPS = 1e-15


def rank3_diag(x):
    eye = torch.eye(x.size(1), device=x.device, dtype=x.dtype)
    return eye * x.unsqueeze(2).expand(*x.size(), x.size(1))


def rank3_trace(x):
    return torch.einsum("ijj->i", x)


def normalize_dense_pool_adjacency(adj):
    """Remove pooled self-loops and normalize without singular gradients."""
    adj = adj.clone()
    indices = torch.arange(adj.size(-1), device=adj.device)
    adj[:, indices, indices] = 0
    epsilon = max(EPS, torch.finfo(adj.dtype).tiny)
    degree = adj.sum(dim=-1).clamp_min(epsilon).sqrt().unsqueeze(-1)
    return (adj / degree) / degree.transpose(1, 2)


def normalize_diffpool_adjacency(adj):
    """Bound DiffPool message scale while retaining its pooled self-loops."""
    epsilon = max(EPS, torch.finfo(adj.dtype).tiny)
    degree = adj.abs().sum(dim=-1).clamp_min(epsilon).sqrt().unsqueeze(-1)
    return (adj / degree) / degree.transpose(1, 2)


def dense_pool_orthogonality_loss(s):
    """Compute the assignment penalty with a safe normalization denominator."""
    ss = s.transpose(1, 2) @ s
    identity = torch.eye(s.size(-1), device=s.device, dtype=s.dtype)
    epsilon = max(EPS, torch.finfo(s.dtype).tiny)
    return torch.linalg.norm(
        ss / torch.linalg.norm(ss, dim=(-1, -2), keepdim=True).clamp_min(epsilon)
        - identity / torch.linalg.norm(identity),
        dim=(-1, -2),
    ).mean()


def stable_dense_mincut_pool(x, adj, s, mask=None):
    """MinCut pooling with finite losses and gradients for edgeless graphs."""
    x = x.unsqueeze(0) if x.dim() == 2 else x
    adj = adj.unsqueeze(0) if adj.dim() == 2 else adj
    s = s.unsqueeze(0) if s.dim() == 2 else s
    s = torch.softmax(s, dim=-1)
    if mask is not None:
        valid = mask.reshape(x.size(0), x.size(1), 1).to(x.dtype)
        x, s = x * valid, s * valid
    out = s.transpose(1, 2) @ x
    out_adj = s.transpose(1, 2) @ adj @ s
    numerator = rank3_trace(out_adj)
    denominator = (s.square() * adj.sum(dim=-1, keepdim=True)).sum(dim=(1, 2))
    epsilon = max(EPS, torch.finfo(s.dtype).tiny)
    mincut_loss = -(numerator / denominator.clamp_min(epsilon)).mean()
    ortho_loss = dense_pool_orthogonality_loss(s)
    return out, normalize_dense_pool_adjacency(out_adj), mincut_loss, ortho_loss


class StableDMoNPooling(DMoNPooling):
    """Preserve DMoN's objectives while guarding zero-degree normalization."""

    def forward(self, x, adj, mask=None):
        x = x.unsqueeze(0) if x.dim() == 2 else x
        adj = adj.unsqueeze(0) if adj.dim() == 2 else adj
        s = self.mlp(x)
        s = F.dropout(s, self.dropout, training=self.training)
        s = torch.softmax(s, dim=-1)
        if mask is not None:
            valid = mask.reshape(x.size(0), x.size(1), 1).to(x.dtype)
            x, s = x * valid, s * valid
        out = F.selu(s.transpose(1, 2) @ x)
        out_adj = s.transpose(1, 2) @ adj @ s
        degrees = adj.sum(dim=1).transpose(0, 1)
        epsilon = max(EPS, torch.finfo(s.dtype).tiny)
        mass = degrees.sum().clamp_min(epsilon)
        left = s.transpose(1, 2) @ degrees
        right = degrees.transpose(0, 1) @ s
        normalizer = (left @ right) / 2 / mass
        spectral_loss = (-rank3_trace(out_adj - normalizer) / 2 / mass).mean()
        ortho_loss = dense_pool_orthogonality_loss(s)
        ss = s.transpose(1, 2) @ s
        cluster_loss = torch.norm(ss.sum(dim=-1)) / adj.size(1) * s.size(-1) ** 0.5 - 1
        return (
            s, out, normalize_dense_pool_adjacency(out_adj),
            spectral_loss, ortho_loss, cluster_loss,
        )


def dense_hosc_pool(x, adj, s, mask=None, mu=0.5, alpha=0.5):
    """HoscPool from the benchmark paper, used with dense batches."""
    s = torch.softmax(s, dim=-1)
    batch_size, num_nodes, _ = x.size()
    k = s.size(-1)
    if mask is not None:
        valid = mask.view(batch_size, num_nodes, 1).to(x.dtype)
        x, s = x * valid, s * valid
    out = s.transpose(1, 2) @ x
    out_adj = s.transpose(1, 2) @ adj @ s
    motif_adj = (adj @ adj) * adj
    motif_out_adj = s.transpose(1, 2) @ motif_adj @ s
    mincut_loss = x.new_zeros(())
    hosc_loss = x.new_zeros(())
    if alpha < 1:
        sas = torch.einsum("ijj->ij", out_adj)
        degree = rank3_diag(torch.einsum("ijk->ij", adj))
        sds = s.transpose(1, 2) @ degree @ s
        sds = torch.einsum("ijj->ij", sds) + EPS
        mincut_loss = -(sas / sds).sum(dim=1).mean() / k
    if alpha > 0:
        sas = torch.einsum("ijj->ij", motif_out_adj)
        motif_degree = rank3_diag(torch.einsum("ijk->ij", motif_adj))
        sds = s.transpose(1, 2) @ motif_degree @ s
        sds = torch.einsum("ijj->ij", sds) + EPS
        hosc_loss = -(sas / sds).sum(dim=1).mean() / k
    hosc_loss = (1 - alpha) * mincut_loss + alpha * hosc_loss
    ss = s.transpose(1, 2) @ s
    identity = torch.eye(k, device=x.device, dtype=x.dtype)
    ortho = torch.linalg.norm(
        ss / torch.linalg.norm(ss, dim=(-1, -2), keepdim=True)
        - identity / torch.linalg.norm(identity),
        dim=(-1, -2),
    ).mean()
    out_adj = out_adj.clone()
    ind = torch.arange(k, device=x.device)
    out_adj[:, ind, ind] = 0
    degree = torch.sqrt(torch.einsum("ijk->ij", out_adj) + EPS)[:, :, None]
    out_adj = (out_adj / degree) / degree.transpose(1, 2)
    return out, out_adj, hosc_loss, mu * ortho


def dense_just_balance_pool(x, adj, s, mask=None):
    """Just Balance pooling from the benchmark paper."""
    s = torch.softmax(s, dim=-1)
    batch_size, num_nodes, _ = x.size()
    k = s.size(-1)
    if mask is not None:
        valid = mask.view(batch_size, num_nodes, 1).to(x.dtype)
        x, s = x * valid, s * valid
    out = s.transpose(1, 2) @ x
    out_adj = s.transpose(1, 2) @ adj @ s
    loss = -(rank3_trace(torch.sqrt(s.transpose(1, 2) @ s + EPS))).mean()
    loss = loss / torch.sqrt(x.new_tensor(float(num_nodes * k)))
    out_adj = out_adj.clone()
    ind = torch.arange(k, device=x.device)
    out_adj[:, ind, ind] = 0
    degree = torch.sqrt(torch.einsum("ijk->ij", out_adj) + EPS)[:, :, None]
    out_adj = (out_adj / degree) / degree.transpose(1, 2)
    return out, out_adj, loss


class DensePoolingStage(nn.Module):
    """One dense pooling stage for paper and baseline methods."""

    def __init__(
        self, hidden: int, num_clusters: int, model: str, pratio: float,
        mp_layer: str = "graphconv",
    ):
        super().__init__()
        self.model = model
        self.pratio = pratio
        self.num_clusters = num_clusters
        self.assignment = make_message_passing_layer(
            mp_layer, hidden, num_clusters, dense=True
        )
        self.asym = (
            AsymCheegerCutAdapter(hidden, num_clusters, compute_auxiliary_loss=False)
            if model == "asym" else None
        )
        self.dmon = StableDMoNPooling([hidden, hidden], num_clusters) if model == "dmon" else None

    def forward(self, x, adj, mask):
        if self.model in PROJECTION_POOLS and mask is not None:
            x, adj, pooled_mask = random_dense_pool(x, adj, self.pratio, self.model, mask)
            return x, adj, pooled_mask, x.new_zeros(())

        if self.model in PROJECTION_POOLS or self.model in {"count1", "count2", "count4"}:
            x, adj = random_dense_pool(
                x,
                adj,
                self.pratio,
                self.model,
            )
            pooled_mask = x.new_ones(x.size(0), x.size(1), dtype=torch.bool)
            return x, adj, pooled_mask, x.new_zeros(())

        if self.model == "asym":
            pooled_x, pooled_adj, tv_loss, balance_loss = self.asym(x, adj, mask)
            pooled_mask = pooled_x.new_ones(
                pooled_x.size(0), pooled_x.size(1), dtype=torch.bool
            )
            return pooled_x, pooled_adj, pooled_mask, tv_loss + balance_loss

        if self.model == "dmon":
            _, pooled_x, pooled_adj, spectral_loss, ortho_loss, cluster_loss = self.dmon(
                x, adj, mask=mask
            )
            pooled_mask = x.new_ones(
                pooled_x.size(0), pooled_x.size(1), dtype=torch.bool
            )
            return pooled_x, pooled_adj, pooled_mask, spectral_loss + ortho_loss + cluster_loss

        assignment = self.assignment(x, adj, mask=mask)

        if self.model == "hosc":
            pooled_x, pooled_adj, hosc_loss, ortho_loss = dense_hosc_pool(
                x, adj, assignment, mask=mask, mu=0.5, alpha=0.5
            )
            pooled_mask = x.new_ones(
                pooled_x.size(0), pooled_x.size(1), dtype=torch.bool
            )
            return pooled_x, pooled_adj, pooled_mask, hosc_loss + ortho_loss

        if self.model == "justb":
            pooled_x, pooled_adj, balance_loss = dense_just_balance_pool(
                x, adj, assignment, mask=mask
            )
            pooled_mask = x.new_ones(
                pooled_x.size(0), pooled_x.size(1), dtype=torch.bool
            )
            return pooled_x, pooled_adj, pooled_mask, balance_loss

        if self.model == "diff":
            x, adj, link_loss, entropy_loss = dense_diff_pool(
                x, adj, assignment, mask=mask
            )
            auxiliary_loss = link_loss + entropy_loss
            adj = normalize_diffpool_adjacency(adj)
        else:
            x, adj, mincut_loss, orthogonality_loss = stable_dense_mincut_pool(
                x, adj, assignment, mask=mask
            )
            auxiliary_loss = mincut_loss + orthogonality_loss

        pooled_mask = x.new_ones(x.size(0), x.size(1), dtype=torch.bool)
        return x, adj, pooled_mask, auxiliary_loss


def random_dense_pool(x, adj, pratio, model, mask=None):
    """Apply a batched Gaussian, Uniform, or CountSketch pooling operator."""
    if model in PROJECTION_POOLS:
        return PROJECTION_POOLS[model](x, adj, pratio, mask)

    num_clusters = max(1, int(round(pratio * x.size(1))))
    q = {"count1": 1, "count2": 2, "count4": 4}[model]
    return countsketch_dense_pool(x, adj, num_clusters, q)


def countsketch_dense_pool(x, adj, num_clusters, q):
    """Batched version of the original CountSketch pooling function.

    The original function constructs a sketch matrix ``S`` and returns::

        X' = S @ X
        A' = S @ A @ S.T

    This implementation performs the same two mathematical operations, but
    stores only the non-zero cluster assignments and signs.  The change is
    needed because the dense ``S`` matrix contains mostly zeros for Count1,
    Count2, and Count4.  The input is also batched, so tensors have a leading
    batch dimension that is absent from the original single-graph function.
    """
    batch_size, num_nodes, feature_dim = x.shape
    if q > num_clusters:
        raise ValueError(
            f"CountSketch q={q} cannot exceed {num_clusters} clusters"
        )

    # Original code: choose q cluster locations for every node before building S.T.
    # New code: store those locations directly instead of constructing dense S.T.
    rows = torch.randint(
        num_clusters,
        (batch_size, num_nodes, q),
        device=x.device,
    )

    # Original q>1 code uses topk to sample q distinct locations without replacement.
    # Resampling only duplicates preserves that same distinct-assignment requirement.
    for assignment in range(1, q):
        duplicate = (
            rows[:, :, assignment, None] == rows[:, :, :assignment]
        ).any(dim=-1)
        while duplicate.any():
            replacement = torch.randint(
                num_clusters,
                duplicate.shape,
                device=x.device,
            )
            rows[:, :, assignment] = torch.where(
                duplicate,
                replacement,
                rows[:, :, assignment],
            )
            duplicate = (
                rows[:, :, assignment, None] == rows[:, :, :assignment]
            ).any(dim=-1)

    # Original code: assign independent Rademacher signs to the non-zero entries of S.
    # The signs are stored directly because S itself is no longer materialized.
    scale = q ** -0.5
    signs = x.new_empty(batch_size, num_nodes, q).random_(2)
    signs = signs.mul_(2 * scale).sub_(scale)

    # The original function handles one graph, while this model handles B graphs.
    # Offsets keep cluster IDs from different graphs independent during batching.
    graph_offsets = (
        torch.arange(batch_size, device=x.device).view(batch_size, 1, 1)
        * num_clusters
    )
    flat_clusters = (rows + graph_offsets).reshape(-1)

    # Original step: X' = S @ X.
    # Equivalent batched step: add each signed node feature to its assigned cluster.
    pooled_x = x.new_zeros(batch_size * num_clusters, feature_dim)
    signed_x = (x.unsqueeze(2) * signs.unsqueeze(-1)).reshape(-1, feature_dim)
    pooled_x.index_add_(0, flat_clusters, signed_x)
    pooled_x = pooled_x.view(batch_size, num_clusters, feature_dim)

    # Original first adjacency step: compute S @ A.
    # Each signed adjacency row is accumulated into its assigned cluster.
    pooled_left = x.new_zeros(batch_size * num_clusters, num_nodes)
    for assignment in range(q):
        cluster_ids = (
            rows[:, :, assignment] + graph_offsets[:, :, 0]
        ).reshape(-1)
        signed_rows = adj * signs[:, :, assignment].unsqueeze(-1)
        pooled_left.index_add_(0, cluster_ids, signed_rows.reshape(-1, num_nodes))
    pooled_left = pooled_left.view(batch_size, num_clusters, num_nodes)

    # Original second adjacency step: compute (S @ A) @ S.T.
    # Scatter-add performs the same column assignment without constructing S.T.
    pooled_adj = x.new_zeros(batch_size, num_clusters, num_clusters)
    for assignment in range(q):
        values = pooled_left * signs[:, :, assignment].unsqueeze(1)
        target_clusters = rows[:, :, assignment].unsqueeze(1).expand(
            batch_size, num_clusters, num_nodes
        )
        pooled_adj.scatter_add_(2, target_clusters, values)

    return pooled_x, pooled_adj


class DensePool(nn.Module):
    """Dense counterpart with the same architecture as SparsePooling."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        model: str = "diff",
        hidden: int = 32,
        pratio: float = 0.5,
        dropout: float = 0.2,
        max_nodes: int = 500,
        output_dim=None,
        mp_layer: str = "graphconv",
    ):
        super().__init__()

        dense_models = {
            "diff", "mincut", *PROJECTION_POOLS,
            "count1", "count2", "count4",
            "dmon", "hosc", "justb", "asym",
        }
        if model not in dense_models:
            raise ValueError(f"model must be one of {sorted(dense_models)}")

        if model == "dmon":
            # Researcher-requested DMoN default: four clusters at each stage.
            num_clusters = 4
            second_num_clusters = 4
        else:
            num_clusters = max(1, int(round(pratio * max_nodes)))
            second_num_clusters = max(1, int(round(pratio * num_clusters)))
        self.max_nodes = max_nodes
        self.mp_layer = mp_layer
        self.conv1 = make_message_passing_layer(mp_layer, input_dim, hidden, dense=True)
        if mp_layer == "gcn" and (model in PROJECTION_POOLS or model in COUNT_MODELS):
            self.conv2 = SignedDenseGCNConv(hidden, hidden)
            self.conv3 = SignedDenseGCNConv(hidden, hidden)
        else:
            self.conv2 = make_message_passing_layer(mp_layer, hidden, hidden, dense=True)
            self.conv3 = make_message_passing_layer(mp_layer, hidden, hidden, dense=True)
        self.pool1 = DensePoolingStage(
            hidden, num_clusters, model, pratio, mp_layer=mp_layer
        )
        self.pool2 = DensePoolingStage(
            hidden, second_num_clusters, model, pratio, mp_layer=mp_layer
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(
            2 * hidden, num_classes if output_dim is None else output_dim
        )
        self.last_pool_time = 0.0
        self.last_auxiliary_loss = None
        self._pool_events = []
        self._pool_cpu_time = 0.0

    def _timed_pool(self, pool, x, adj, mask):
        if x.is_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            result = pool(x, adj, mask)
            end_event.record()
            self._pool_events.append((start_event, end_event))
            return result

        pool_start = time.perf_counter()
        result = pool(x, adj, mask)
        self._pool_cpu_time += time.perf_counter() - pool_start
        return result

    def finish_pool_timing(self):
        """Resolve asynchronous CUDA pool timings for the current window."""
        if self._pool_events:
            torch.cuda.synchronize()
            self.last_pool_time = sum(
                start.elapsed_time(end) / 1000.0
                for start, end in self._pool_events
            )
            self._pool_events.clear()
        else:
            self.last_pool_time = self._pool_cpu_time
        self._pool_cpu_time = 0.0

    def reset_pool_timing(self):
        """Start a new pooling-timing measurement window."""
        self._pool_events.clear()
        self._pool_cpu_time = 0.0
        self.last_pool_time = 0.0

    def forward(
        self, x, edge_index=None, batch=None, adj=None, mask=None,
        edge_weight=None,
    ):
        # Input preparation: use precomputed dense tensors when available.
        if adj is None or mask is None:
            x, mask = to_dense_batch(x, batch, max_num_nodes=self.max_nodes)
            adj = to_dense_adj(
                edge_index,
                batch=batch,
                edge_attr=edge_weight,
                max_num_nodes=self.max_nodes,
            )

        # GCNConv: input_dim -> hidden.
        x = self.conv1(x, adj, mask=mask)

        # ReLU
        x = x.relu()

        # Dropout
        x = self.dropout(x)

        # Pooling: ratio = pratio.
        x, adj, mask, auxiliary_loss_1 = self._timed_pool(
            self.pool1, x, adj, mask
        )

        # GCNConv: hidden -> hidden.
        x = self.conv2(x, adj, mask=mask)

        # ReLU
        x = x.relu()

        # Dropout
        x = self.dropout(x)

        # Pooling: ratio = pratio.
        x, adj, mask, auxiliary_loss_2 = self._timed_pool(
            self.pool2, x, adj, mask
        )

        # GCNConv: hidden -> hidden.
        x = self.conv3(x, adj, mask=mask)

        # ReLU
        x = x.relu()

        # Dropout
        x = self.dropout(x)

        # Readout: element-wise mean.
        valid = mask.unsqueeze(-1)
        mean = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)

        # Readout: element-wise max.
        maximum = x.masked_fill(~valid, float("-inf")).max(dim=1).values

        # 2 * hidden-dimensional graph representation.
        graph_representation = torch.cat([mean, maximum], dim=1)

        # Linear output layer.
        output = self.classifier(graph_representation)
        self.last_auxiliary_loss = auxiliary_loss_1 + auxiliary_loss_2
        return output
