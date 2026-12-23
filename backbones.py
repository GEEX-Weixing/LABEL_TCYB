"""Backbones for LABEL. Edges are stored as (source, target)."""

import torch
import torch.nn.functional as F
from torch import nn


class GCN(nn.Module):
    """Two-layer GCN with a shared first layer and sparse aggregation."""

    def __init__(self, feat_dim, hidden_dim, class_dim, dropout=0.5):
        super().__init__()
        self.lin1 = nn.Linear(feat_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, class_dim)
        for layer in (self.lin1, self.lin2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.dropout = dropout
        self._cache = {}

    def graph(self, edge, x, view):
        # Raw graphs have no loops. Each node receives one implicit self-loop.
        key = (edge._version, len(x), x.device, x.dtype)
        old = self._cache.get(view)
        if old is None or old[0] is not edge or old[1] != key:
            adj = torch.sparse_coo_tensor(
                edge.flip(0), x.new_ones(edge.size(1)), (len(x), len(x))
            ).coalesce()
            degree = torch.bincount(edge[1], minlength=len(x)).to(x.dtype) + 1
            self._cache[view] = (edge, key, adj, degree)
        return self._cache[view][2:]

    @staticmethod
    def propagate(layer, x, graph, candidates):
        adj, degree = graph
        if candidates is not None:
            src, dst, weight = candidates
            degree = degree.index_add(0, dst, weight)
        scale = degree.rsqrt().unsqueeze(1)
        h = F.linear(x, layer.weight) * scale
        out = torch.sparse.mm(adj, h) + h
        if candidates is not None:
            # Differentiate only the local edge values and their degree factors.
            out = out.index_add(0, dst, h[src] * weight[:, None])
        return out * scale + layer.bias

    def forward(self, x, edge, second=None, candidates=None):
        graph = self.graph(edge, x, 0)
        h = self.propagate(self.lin1, x, graph, candidates)
        if self.training and len(h) == 1:
            h = F.batch_norm(h, self.bn.running_mean, self.bn.running_var,
                             self.bn.weight, self.bn.bias, False)
        else:
            h = self.bn(h)
        h = F.dropout(F.relu(h), self.dropout, training=self.training)
        z = self.propagate(self.lin2, h, graph, candidates)
        if second is None:
            return z, None
        return z, self.propagate(self.lin2, h, self.graph(second, x, 1), None)


class H2GCN(nn.Module):
    """Separate ego, strict one-hop and strict two-hop channels, k=2."""

    def __init__(self, feat_dim, hidden_dim, class_dim, k=2, dropout=0.5):
        super().__init__()
        self.k, self.dropout = k, dropout
        self.w_embed = nn.Parameter(torch.empty(feat_dim, hidden_dim))
        self.w_classify = nn.Parameter(
            torch.empty((2 ** (k + 1) - 1) * hidden_dim, class_dim)
        )
        nn.init.xavier_uniform_(self.w_embed)
        nn.init.xavier_uniform_(self.w_classify)
        self._cache = {}

    def graph(self, edge, n, view):
        previous = self._cache.get(view)
        if (
            previous is not None
            and previous[0] is edge
            and previous[1] == edge._version
        ):
            return previous[2]

        def sparse(idx, val=None):
            if val is None:
                val = torch.ones(idx.shape[1], device=edge.device)
            return torch.sparse_coo_tensor(idx, val, (n, n)).coalesce()

        def normalized(idx):
            row, col = idx
            d = torch.bincount(row, minlength=n).float().clamp_min(1).rsqrt()
            return sparse(idx, d[row] * d[col])

        one = sparse(edge.flip(0))
        two = torch.sparse.mm(one, one).coalesce().indices()
        row, col = two
        exclude = torch.isin(row * n + col, edge[1] * n + edge[0])
        adj = normalized(one.indices()), normalized(two[:, (row != col) & ~exclude])
        self._cache[view] = (edge, edge._version, adj)
        return adj

    def forward(self, x, edge, second=None):
        init = F.relu(x @ self.w_embed)

        def branch(e, i):
            a, b = self.graph(e, len(x), i)
            rs = [init]
            for _ in range(self.k):
                rs.append(
                    F.relu(
                        torch.cat(
                            [torch.sparse.mm(a, rs[-1]), torch.sparse.mm(b, rs[-1])], 1
                        )
                    )
                )
            return (
                F.dropout(torch.cat(rs, dim=1), self.dropout, self.training)
                @ self.w_classify
            )

        return branch(edge, 0), None if second is None else branch(second, 1)
