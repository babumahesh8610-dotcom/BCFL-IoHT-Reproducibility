from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

def _minmax(x):
    x = np.asarray(x, dtype=float)
    span = x.max() - x.min()
    return np.zeros_like(x) if span == 0 else (x - x.min()) / span

def build_device_metadata(client_ids, seed=42, metadata_csv=None):
    ids = list(client_ids)
    if metadata_csv:
        df = pd.read_csv(metadata_csv)
        required = {"client_id","residual_energy","distance_to_bs"}
        if not required.issubset(df.columns):
            raise ValueError(f"Device metadata must contain {required}")
        df = df.set_index("client_id").loc[ids].reset_index()
        return df
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "client_id": ids,
        "residual_energy": rng.uniform(0.45, 1.0, len(ids)),
        "distance_to_bs": rng.uniform(0.05, 1.0, len(ids)),
    })

def cluster_clients(partitions, y, n_clusters=4, seed=42, metadata_csv=None,
                    energy_weight=0.40, distance_weight=0.35, similarity_weight=0.25):
    ids = sorted(partitions)
    meta = build_device_metadata(ids, seed, metadata_csv)
    global_rate = float(np.mean(y))
    rows = []
    for cid in ids:
        idx = partitions[cid]
        attack_rate = float(np.mean(y[idx])) if len(idx) else 0.0
        sim = 1.0 - abs(attack_rate - global_rate)
        m = meta[meta.client_id == cid].iloc[0]
        rows.append([cid, m.residual_energy, m.distance_to_bs, sim])
    arr = np.asarray([r[1:] for r in rows], dtype=float)
    arr[:,0] = _minmax(arr[:,0])
    arr[:,1] = 1.0 - _minmax(arr[:,1])  # closer is better
    arr[:,2] = _minmax(arr[:,2])
    weighted = arr * np.array([energy_weight, distance_weight, similarity_weight])
    k = min(n_clusters, len(ids))
    labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(weighted)
    out = pd.DataFrame(rows, columns=["client_id","residual_energy","distance_to_bs","data_similarity"])
    out["cluster"] = labels.astype(int)
    return out

def active_clients(cluster_df, round_idx, odd_even=True):
    if not odd_even:
        return cluster_df.client_id.astype(int).tolist()
    # Human-readable cluster indices are 1..K.
    cluster_num = cluster_df["cluster"].astype(int) + 1
    parity = 1 if round_idx % 2 == 1 else 0
    mask = (cluster_num % 2) == parity
    active = cluster_df.loc[mask, "client_id"].astype(int).tolist()
    if not active:
        active = cluster_df.client_id.astype(int).tolist()
    return active

class SmoothWeightedRoundRobin:
    def __init__(self, client_ids, weights=None):
        self.ids = list(client_ids)
        self.weights = {i: float((weights or {}).get(i, 1.0)) for i in self.ids}
        self.current = {i: 0.0 for i in self.ids}
        self.total = sum(self.weights.values())
    def next(self):
        for i in self.ids:
            self.current[i] += self.weights[i]
        chosen = max(self.ids, key=lambda i: self.current[i])
        self.current[chosen] -= self.total
        return chosen
