"""Local candidate generation, sequential LAER and straight-through Mask-LAER."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch_geometric.utils import coalesce

from backbones import GCN


def candidates(edge, groups, n):
    """Only existing edges inside the candidate set are replaceable."""
    pairs = [torch.combinations(g.unique(), r=2) for g in groups if len(g) > 1]
    if not pairs:
        return edge, edge.new_empty((2, 0))
    pairs = torch.cat(pairs).unique(dim=0).T.contiguous()
    u, v = edge
    old = torch.minimum(u, v) * n + torch.maximum(u, v)
    pool = pairs[0] * n + pairs[1]
    return edge[:, ~torch.isin(old, pool)], pairs


def combine(outside, pairs):
    return torch.cat([outside, pairs, pairs.flip(0)], 1)


@contextmanager
def frozen(net):
    mode = net.training
    grads = [p.requires_grad for p in net.parameters()]
    net.eval().requires_grad_(False)
    try:
        yield
    finally:
        for p, grad in zip(net.parameters(), grads):
            p.requires_grad_(grad)
        net.train(mode)


def local_edges(pairs, mask):
    u, v = pairs
    return torch.cat((u, v)), torch.cat((v, u)), mask.repeat(2)


@torch.no_grad()
def laer(net, x, outside, pairs, groups):
    active = torch.ones(pairs.shape[1], device=x.device, dtype=torch.bool)
    nodes = torch.cat(groups).unique()

    def prediction():
        if isinstance(net, GCN):
            logits, _ = net(x, outside, candidates=local_edges(pairs, active.to(x.dtype)))
        else:
            logits, _ = net(x, combine(outside, pairs[:, active]))
        return logits[nodes].softmax(-1).max(-1)

    score, pred = prediction()
    for i in range(len(active)):
        active[i] = False
        new_score, new_pred = prediction()
        if (new_pred != pred).any() or (new_score < score).any():
            active[i] = True
        else:
            score, pred = new_score, new_pred
    return active


def mask_laer(net, x, outside, pairs, train_y, steps, lr):
    u = torch.nn.Parameter(x.new_full((pairs.shape[1],), 0.5))
    opt = torch.optim.Adam([u], lr=lr)
    labeled = train_y >= 0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        bits = (torch.rand_like(u) <= u).to(u.dtype)
        mask = u + (bits - u).detach()
        logits, _ = net(x, outside, candidates=local_edges(pairs, mask))
        loss = F.cross_entropy(logits[labeled], train_y[labeled])
        loss.backward()
        if not torch.isfinite(u.grad).all():
            raise FloatingPointError("Nonfinite mask gradient")
        opt.step()
        with torch.no_grad():
            u.clamp_(0, 1)
    return u.detach() >= 0.5


def rewire(net, x, edge, groups, train_y, mode, lr):
    outside, pairs = candidates(edge, groups, len(x))
    if pairs.numel() == 0:
        return edge
    with frozen(net):
        if mode == "laer":
            active = laer(net, x, outside, pairs, groups)
        else:
            active = mask_laer(
                net, x, outside, pairs, train_y, 20, lr
            )
    return coalesce(combine(outside, pairs[:, active]), num_nodes=len(x))
