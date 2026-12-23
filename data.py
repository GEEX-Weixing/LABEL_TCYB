"""Dataset registry and shared, percentage-based stratified splits."""

import gzip
import secrets
import zipfile
from fractions import Fraction
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import (
    Amazon,
    Coauthor,
    HeterophilousGraphDataset,
    Planetoid as BasePlanetoid,
    WebKB,
    WikipediaNetwork,
)
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import coalesce, remove_self_loops


class Planetoid(BasePlanetoid):
    def download(self):
        base = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data"
        for name in self.raw_file_names:
            target = Path(self.raw_dir) / name
            tmp = target.with_suffix(target.suffix + ".part")
            urlretrieve(f"{base}/{name}", tmp)
            tmp.replace(target)


RATES = {
    "cora": (0.5, 1, 2),
    "citeseer": (0.5, 1, 2),
    "pubmed": (0.03, 0.06, 0.1),
    "computers": (0.15, 0.2, 0.25),
    "cs": (0.5, 1, 1.5),
    "arxiv": (0.1, 0.2, 0.3),
    "texas": (3, 6, 9),
    "wisconsin": (2, 4, 6),
    "chameleon": (0.2, 0.4, 0.6),
    "squirrel": (0.1, 0.2, 0.3),
    "amazon-ratings": (0.03, 0.06, 0.1),
}
PYG = dict(
    cora=(Planetoid, "Cora"),
    citeseer=(Planetoid, "CiteSeer"),
    pubmed=(Planetoid, "PubMed"),
    computers=(Amazon, "Computers"),
    cs=(Coauthor, "CS"),
    texas=(WebKB, "Texas"),
    wisconsin=(WebKB, "Wisconsin"),
    chameleon=(WikipediaNetwork, "chameleon"),
    squirrel=(WikipediaNetwork, "squirrel"),
)
PYG["amazon-ratings"] = HeterophilousGraphDataset, "Amazon-ratings"


def canonical(name):
    key = name.strip().lower().replace(" ", "-").replace("_", "-")
    return {
        "ogbn-arxiv": "arxiv",
        "coauthor-cs": "cs",
        "amazon-computers": "computers",
    }.get(key, key)


def arxiv(root):
    # Read the official CSVs directly. Keep the original source -> target orientation.
    path = root / "arxiv.zip"
    if not path.exists():
        tmp = path.with_suffix(".part")
        urlretrieve("https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip", tmp)
        tmp.replace(path)
    with zipfile.ZipFile(path) as z:

        def read(name, dtype):
            with z.open(f"arxiv/raw/{name}.csv.gz") as raw, gzip.open(raw) as stream:
                return torch.from_numpy(np.loadtxt(stream, delimiter=",", dtype=dtype))

        return Data(
            x=read("node-feat", np.float32),
            y=read("node-label", np.int64),
            edge_index=read("edge", np.int64).t().contiguous(),
        )


def load_graph(name, root="data"):
    name, root = canonical(name), Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if name == "arxiv":
        graph = arxiv(root)
    else:
        cls, key = PYG[name]
        graph = cls(root=str(root / key), name=key)[0]
    return Data(
        x=NormalizeFeatures()(Data(x=graph.x.float())).x.contiguous(),
        y=graph.y.long().view(-1),
        edge_index=coalesce(
            remove_self_loops(graph.edge_index)[0], num_nodes=graph.num_nodes
        ),
    )


def class_quota(count, rate):
    fraction = Fraction(str(rate)) / 100
    if not 0 < fraction < 1 or count < 1:
        raise ValueError(
            "Use a percentage strictly between 0 and 100 and nonempty classes"
        )
    return max(1, -(-int(count) * fraction.numerator // fraction.denominator))


def run_keys(root, dataset, rate, run):
    """Share independent split and initialization draws across methods."""
    directory = Path(root) / "runs" / dataset / str(float(rate))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run}.key"
    if not path.exists():
        # Publish a complete key even if two methods start concurrently.
        tmp = directory / secrets.token_hex(16)
        tmp.write_bytes(secrets.token_bytes(16))
        try:
            path.hardlink_to(tmp)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    key = path.read_bytes()
    if len(key) != 16:
        raise ValueError(f"Invalid run key: {path}")
    return int.from_bytes(key[:8], "big"), int.from_bytes(key[8:], "big")


def make_split(y, rate, seed):
    """Ceil each class independently. Pool remaining nodes before the 1:9 split."""
    labels = y.detach().cpu().numpy().reshape(-1)
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    if not np.array_equal(classes, np.arange(len(classes))) or len(classes) < 2:
        raise ValueError("Expected at least two classes, numbered 0 ... C-1")
    parts = []
    for c in classes:
        ids = np.flatnonzero(labels == c)
        parts.append(rng.permutation(ids)[: class_quota(len(ids), rate)])
    train = np.sort(np.concatenate(parts))
    rest = rng.permutation(np.setdiff1d(np.arange(len(labels)), train))
    size = len(rest) // 10
    if not size:
        raise ValueError("The remaining pool is too small for 1:9 validation/test")
    return tuple(
        torch.from_numpy(a.copy()).long()
        for a in (train, np.sort(rest[:size]), np.sort(rest[size:]))
    )
