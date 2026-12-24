import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import dropout_edge

from backbones import GCN, H2GCN
from contrast import expand, local_clusters, n2c_loss, one_hop_batches, snc_loss
from data import RATES, canonical, load_graph, make_split, run_keys
from rewire import rewire


# Backbone training schedule: 100 + 3 * (60 + 40) = 400 epochs.
PRETRAIN_EPOCHS = 100
STAGES = 3
SNC_EPOCHS = 60
N2C_EPOCHS = 40


def fit(data, split, backbone, mode, local, device):
    train, val, test = (idx.to(device) for idx in split)
    x, y, edge = (t.to(device) for t in (data.x, data.y, data.edge_index))
    state = torch.full_like(y, -1)
    state[train] = y[train]
    dims = (x.shape[1], 256, int(state.max()) + 1)
    net = H2GCN(*dims) if backbone == "h2gcn" else GCN(*dims)
    net.to(device)
    lr = 0.0015
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)

    def ce(logits):
        known = state >= 0
        return F.cross_entropy(logits[known], state[known])

    def update(loss):
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    @torch.no_grad()
    def predict():
        net.eval()
        return net(x, edge)[0]

    def adjust():
        _, groups = local_clusters(predict(), state, 10, 0.95)
        return rewire(net, x, edge, groups, state, mode, lr)

    def supervised_step():
        net.train()
        update(ce(net(x, edge)[0]))

    def contrast(z, w, e, f):
        return snc_loss(z, w, e, local=local) + snc_loss(w, z, f, local=local)

    def structural():
        other = dropout_edge(edge, p=0.5, training=True)[0]
        if local:
            batches = list(one_hop_batches(train, [edge, other], len(x), 1024))
            print("Local batch sizes:", [len(idx) for _, idx, _ in batches])
        for _ in range(SNC_EPOCHS):
            net.train()
            if local:
                supervised_step()
                for _, idx, (e, f) in batches:
                    z, w = net(x[idx], e, f)
                    update(0.1 * contrast(z, w, e, f))
                    del z, w
            else:
                z, w = net(x, edge, other)
                loss = contrast(z, w, edge, other)
                update(ce(z) + ce(w) + 0.1 * loss)
                del z, w, loss

    for _ in range(PRETRAIN_EPOCHS):
        supervised_step()
    edge = adjust()
    checkpoints = []
    for stage in range(STAGES):
        structural()
        anchors, groups = local_clusters(predict(), state, 5, 0.95)
        for _ in range(N2C_EPOCHS):
            net.train()
            z, _ = net(x, edge)
            loss = n2c_loss(anchors, groups, z)
            update(ce(z) + 0.5 * loss)
            del z, loss
            if stage == STAGES - 1:
                # Keep epochs 361-400 on CPU until the final graph is available.
                checkpoints.append({
                    k: v.detach().to("cpu", copy=True)
                    for k, v in net.state_dict().items()
                })
        _, groups = local_clusters(predict(), state, 5, 0.95)
        state = expand(state, groups)
        edge = adjust()

    # Compare checkpoints on the same final graph used for testing.
    # Validation performs no further training or rewiring.
    best = -1
    for checkpoint in checkpoints:
        net.load_state_dict(checkpoint)
        correct = int((predict()[val].argmax(-1) == y[val]).sum())
        if correct > best:
            best = correct
            weights = checkpoint
    net.load_state_dict(weights)
    return int((predict()[test].argmax(-1) == y[test]).sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=canonical, choices=list(RATES), default="cora")
    parser.add_argument("--label_rate", type=float, help="Percentage of labels per class")
    parser.add_argument("--backbone", choices=["gcn", "h2gcn"], default="gcn")
    parser.add_argument("--laer_mode", choices=["laer", "mask_laer"], default="laer")
    parser.add_argument("--root", default="data")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.laer_mode == "mask_laer" and args.backbone != "gcn":
        parser.error("Mask-LAER requires GCN")
    if args.runs < 1:
        parser.error("--runs must be positive")
    rate = args.label_rate if args.label_rate is not None else RATES[args.dataset][1]
    if not 0 < rate < 100:
        parser.error("--label_rate must be between 0 and 100")
    device = torch.device(args.device)
    torch.set_num_threads(16 if device.type == "cuda" else min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    data = load_graph(args.dataset, args.root)
    scores, peaks = [], []
    for i in range(args.runs):
        split_key, init_key = run_keys(args.root, args.dataset, rate, i)
        split = make_split(data.y, rate, split_key)
        torch.manual_seed(init_key)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        correct = fit(data, split, args.backbone, args.laer_mode, args.dataset == "arxiv", device)
        n = len(split[2])
        scores.append(100 * correct / n)
        print(f"Run {i + 1}: {correct}/{n} correct, test accuracy {scores[-1]:.2f}%")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peaks.append(torch.cuda.max_memory_allocated(device) / 2**30)
            print(f"Peak allocated: {peaks[-1]:.3f} GiB")
    if len(scores) > 1:
        print(f"Mean ± SD: {np.mean(scores):.2f} ± {np.std(scores, ddof=1):.2f}%")
        if peaks:
            print(f"Mean peak allocated: {np.mean(peaks):.2f} GiB")


if __name__ == "__main__":
    main()
