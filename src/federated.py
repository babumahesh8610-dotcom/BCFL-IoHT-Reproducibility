from __future__ import annotations
from copy import deepcopy
import time
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

from .data import oversample
from .utils import state_dict_vector, vector_to_state
from .security import clip_update, consistency_scores, poison_update

def _loader(X, y, batch_size, shuffle=True):
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32),
                       torch.as_tensor(y, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

def predict_proba(model, X, device, batch_size=2048):
    model.eval()
    loader = DataLoader(TensorDataset(torch.as_tensor(X, dtype=torch.float32)),
                        batch_size=batch_size, shuffle=False)
    out = []
    with torch.no_grad():
        for (xb,) in loader:
            p = torch.sigmoid(model(xb.to(device))).detach().cpu().numpy()
            out.append(p)
    return np.concatenate(out)

def local_train(global_model, X, y, model_cfg, fed_cfg, pp_cfg, seed, device,
                oversample_training=True):
    if len(np.unique(y)) > 1 and len(y) >= 20:
        Xtr, Xval, ytr, yval = train_test_split(
            X, y, test_size=0.15, stratify=y, random_state=seed
        )
    else:
        Xtr, Xval, ytr, yval = X, X, y, y

    if oversample_training and len(np.unique(ytr)) > 1:
        Xtr, ytr = oversample(Xtr, ytr, seed)

    model = deepcopy(global_model).to(device)
    lr = float(model_cfg.get("learning_rate", 1e-3))
    wd = float(model_cfg.get("weight_decay", 0.0))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loader = _loader(Xtr, ytr, int(fed_cfg.get("batch_size",128)), True)
    pe = None
    dp = pp_cfg.get("differential_privacy", {})
    if dp.get("enabled", False):
        from .privacy import make_private_with_opacus
        model, opt, loader, pe = make_private_with_opacus(
            model, opt, loader, dp.get("noise_multiplier",1.0), dp.get("max_grad_norm",1.0)
        )

    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(int(fed_cfg.get("local_epochs",3))):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    # Opacus wraps model in GradSampleModule.
    raw_model = model._module if hasattr(model, "_module") else model
    prob = predict_proba(raw_model, Xval, device)
    pred = (prob >= 0.5).astype(int)
    quality = float((pred == yval).mean())
    eps = None
    if pe is not None:
        eps = float(pe.get_epsilon(delta=float(dp.get("delta",1e-5))))
    return deepcopy(raw_model.state_dict()), quality, eps

def aggregate_updates(updates, sample_counts, qualities, robust=True, temperature=2.0):
    if not updates:
        raise ValueError("No client updates")
    consistency = consistency_scores(updates) if robust else np.ones(len(updates))
    base = np.asarray(sample_counts, dtype=float)
    q = np.asarray(qualities, dtype=float)
    q = np.clip(q, 1e-3, 1.0)
    w = base * q * np.power(consistency, float(temperature))
    if w.sum() <= 0:
        w = np.ones_like(w)
    w = w / w.sum()
    agg = torch.zeros_like(updates[0])
    for wi, ui in zip(w, updates):
        agg += float(wi) * ui
    return agg, w, consistency

def apply_update(model, update):
    state = model.state_dict()
    current = state_dict_vector(state)
    new_state = vector_to_state(current + update.cpu(), state)
    model.load_state_dict(new_state)
    return model
