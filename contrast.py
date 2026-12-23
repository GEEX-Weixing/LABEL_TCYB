"""Losses and cluster selection used by every backbone. Edge indices are [source,target]."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def one_hop_batches(seeds, views, n, batch_size):
    """Use the same sorted ID map for both views, including nodes isolated by DropEdge."""
    for seed in seeds.split(batch_size):
        inside = torch.zeros(n, dtype=torch.bool, device=seeds.device)
        inside[seed] = True
        edges = [e[:, inside[e[1]]] for e in views]
        ids = torch.cat([seed] + [e[0] for e in edges]).unique(sorted=True)
        lookup = torch.full((n,), -1, dtype=torch.long, device=seeds.device)
        lookup[ids] = torch.arange(len(ids), device=ids.device)
        yield seed, ids, [lookup[e] for e in edges]


def snc_loss(z, other, edge_index, tau=1.0, local=False, block_rows=512):
    """One direction of Eq. (4) or Appendix C."""
    if tau <= 0 or block_rows < 1:
        raise ValueError("Positive temperature and block size required")
    n = len(z)
    h = F.normalize(z, dim=-1)
    cross = (h * F.normalize(other, dim=-1)).sum(-1) / tau
    src, dst = edge_index
    # Group the sparse positives by target once. Exclude diagonal from both sets.
    keep = src != dst
    src, dst = src[keep], dst[keep]
    order = dst.argsort()
    src, dst = src[order], dst[order]
    bounds = torch.arange(0, n, block_rows, device=z.device)
    offsets = torch.searchsorted(dst.contiguous(), bounds).tolist() + [len(src)]

    def rows(h, cross, start, stop, left, right):
        scores = (h[start:stop] @ h.T) / tau
        diag = torch.arange(stop - start, device=z.device)
        pos = torch.zeros_like(scores, dtype=torch.bool)
        pos[dst[left:right] - start, src[left:right]] = True
        # A temporary finite entry avoids logsumexp(-inf,...) on isolated rows.
        has_neighbor = pos.any(1)
        safe = pos.clone()
        safe[diag, diag + start] = ~has_neighbor
        log_pos = scores.masked_fill(~safe, -torch.inf).logsumexp(1)
        log_pos = log_pos.masked_fill(~has_neighbor, -torch.inf)
        log_pos = torch.logaddexp(log_pos, cross[start:stop])
        if local:
            # Setting the diagonal logit to zero leaves exp(0)=1.
            all_scores = scores.clone()
            all_scores[diag, diag + start] = 0
            log_den = all_scores.logsumexp(1)
            log_den = torch.logaddexp(log_den, cross[start:stop])
            valid = torch.ones_like(has_neighbor)
        else:
            excluded = pos.clone()
            excluded[diag, diag + start] = True
            valid = (~excluded).any(1)
            negatives = scores.masked_fill(excluded, -torch.inf)
            # Saturated rows have no negative and are omitted.
            log_den = negatives.masked_fill(~valid[:, None], 0.0).logsumexp(1)
        return (log_den[valid] - log_pos[valid]).sum(), valid.sum()

    total, count = z.new_zeros(()), z.new_zeros((), dtype=torch.long)
    for k, start in enumerate(range(0, n, block_rows)):
        args = (h, cross, start, min(n, start + block_rows), offsets[k], offsets[k + 1])
        if h.requires_grad and n > block_rows:
            value, num = checkpoint(
                rows, *args, use_reentrant=False, preserve_rng_state=False
            )
        else:
            value, num = rows(*args)
        total, count = total + value, count + num
    if not count.item():
        raise ValueError("No valid SNC rows. Check graph size and negative sets.")
    return total / count


def n2c_loss(anchors, clusters, embeddings, temperature=0.5):
    """Eq. (6). Centroids use anchors. Positives include the anchors and KNN additions."""
    if temperature <= 0 or len(anchors) < 2 or len(anchors) != len(clusters):
        raise ValueError("Invalid temperature or cluster count")

    def ids(v):
        return torch.as_tensor(v, dtype=torch.long, device=embeddings.device).unique()

    a = [ids(v) for v in anchors]
    if any(not len(x) for x in a):
        raise ValueError("Every class must have a labeled anchor")
    sets = [torch.cat([x, ids(v)]).unique() for x, v in zip(a, clusters)]
    centers = torch.stack([embeddings[x].mean(0) for x in a])
    union = torch.cat(sets).unique(sorted=True)
    pos = torch.zeros(len(sets), len(union), device=union.device, dtype=torch.bool)
    for i, v in enumerate(sets):
        pos[i, torch.searchsorted(union, v)] = True
    if pos.all(1).any():
        raise ValueError("Each cluster needs at least one negative")
    scores = F.normalize(centers, dim=-1) @ F.normalize(embeddings[union], dim=-1).T
    scores = scores / temperature
    return (
        scores.masked_fill(pos, -torch.inf).logsumexp(1)
        - scores.masked_fill(~pos, -torch.inf).logsumexp(1)
    ).mean()


@torch.no_grad()
def local_clusters(logits, train_y, k, pmax):
    """Exact KNN. Retain at most k distinct high-confidence additions per class."""
    probs = logits.softmax(-1)
    confidence, predicted = probs.max(1)
    anchors, groups = [], []
    for c in range(logits.shape[1]):
        seed = (train_y == c).nonzero().flatten()
        if not len(seed):
            raise ValueError("Missing class anchor")
        anchors.append(seed)
        pool = (
            ((train_y < 0) & (predicted == c) & (confidence >= pmax))
            .nonzero()
            .flatten()
        )
        # Minimum distance to any same-class anchor, with one query in memory.
        if len(pool) > k:
            values = logits[pool]
            dist = torch.full((len(pool),), torch.inf, device=logits.device)
            norms = values.square().sum(1)
            for q in logits[seed]:
                dist = torch.minimum(
                    dist, norms + q.square().sum() - 2 * torch.mv(values, q)
                )
            pool = pool[dist.topk(k, largest=False).indices]
        groups.append(torch.cat((seed, pool)))
    return anchors, groups


@torch.no_grad()
def expand(train_y, groups):
    result = train_y.clone()
    for c, group in enumerate(groups):
        result[group[train_y[group] < 0]] = c
    return result
