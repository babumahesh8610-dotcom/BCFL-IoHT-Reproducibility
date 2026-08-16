from __future__ import annotations
import numpy as np

def iid_partition(y, n_clients, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    chunks = np.array_split(idx, n_clients)
    return {i: c.astype(int) for i, c in enumerate(chunks)}

def dirichlet_partition(y, n_clients, alpha=0.5, seed=42, min_samples=20, max_tries=200):
    y = np.asarray(y)
    classes = np.unique(y)
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        buckets = [[] for _ in range(n_clients)]
        for cls in classes:
            cls_idx = np.where(y == cls)[0]
            rng.shuffle(cls_idx)
            proportions = rng.dirichlet(np.full(n_clients, alpha))
            cuts = (np.cumsum(proportions)[:-1] * len(cls_idx)).astype(int)
            pieces = np.split(cls_idx, cuts)
            for i, p in enumerate(pieces):
                buckets[i].extend(p.tolist())
        sizes = [len(b) for b in buckets]
        if min(sizes) >= min_samples:
            return {i: np.asarray(rng.permutation(b), dtype=int) for i, b in enumerate(buckets)}
    raise RuntimeError(
        f"Could not create Dirichlet split with min_samples={min_samples}; "
        "reduce client count/min_samples or increase alpha."
    )

def make_partition(y, n_clients, kind="dirichlet", alpha=0.5, seed=42, min_samples=20):
    if kind == "iid":
        return iid_partition(y, n_clients, seed)
    if kind == "dirichlet":
        return dirichlet_partition(y, n_clients, alpha, seed, min_samples)
    raise ValueError(f"Unsupported partition type: {kind}")

def client_class_distribution(y, partitions):
    classes = np.unique(y)
    out = {}
    for cid, idx in partitions.items():
        counts = np.array([(y[idx] == c).sum() for c in classes], dtype=float)
        out[cid] = counts / max(counts.sum(), 1.0)
    return out
