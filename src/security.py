from __future__ import annotations
import numpy as np
import torch

def clip_update(update, max_norm=10.0):
    norm = float(torch.linalg.vector_norm(update))
    if max_norm and norm > max_norm:
        return update * (max_norm / (norm + 1e-12))
    return update

def poison_update(update, attack="none", scale=5.0, seed=42):
    if attack in (None, "none"):
        return update
    if attack == "sign_flip":
        return -float(scale) * update
    if attack == "scale":
        return float(scale) * update
    if attack == "gaussian":
        gen = torch.Generator().manual_seed(seed)
        noise = torch.randn(update.shape, generator=gen, dtype=update.dtype)
        return update + float(scale) * update.std().clamp_min(1e-6) * noise
    raise ValueError(f"Unsupported attack: {attack}")

def consistency_scores(updates):
    if len(updates) <= 1:
        return np.ones(len(updates), dtype=float)
    X = torch.stack(updates)
    center = X.median(dim=0).values
    dist = torch.linalg.vector_norm(X - center, dim=1).cpu().numpy()
    med = np.median(dist)
    mad = np.median(np.abs(dist - med)) + 1e-12
    z = np.maximum(0.0, (dist - med) / (1.4826 * mad))
    return np.exp(-z)
