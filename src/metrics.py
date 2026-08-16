from __future__ import annotations
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, roc_auc_score, average_precision_score,
    confusion_matrix, balanced_accuracy_score
)

def binary_metrics(y_true, prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0,1]).ravel()
    out = {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "specificity": tn / max(tn + fp, 1),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "mcc": matthews_corrcoef(y_true, pred) if len(np.unique(pred)) > 1 else 0.0,
        "detection_rate": tp / max(tp + fn, 1),
        "false_positive_rate": fp / max(fp + tn, 1),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    try: out["auc"] = roc_auc_score(y_true, prob)
    except Exception: out["auc"] = float("nan")
    try: out["auprc"] = average_precision_score(y_true, prob)
    except Exception: out["auprc"] = float("nan")
    return {k: float(v) if isinstance(v, (np.floating,float)) else v for k,v in out.items()}

def bootstrap_ci(y_true, prob, metric="f1", samples=200, confidence=0.95, seed=42):
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y_true)
    for _ in range(samples):
        idx = rng.integers(0, n, n)
        if len(np.unique(np.asarray(y_true)[idx])) < 2:
            continue
        vals.append(binary_metrics(np.asarray(y_true)[idx], np.asarray(prob)[idx])[metric])
    if not vals:
        return [float("nan"), float("nan")]
    alpha = (1-confidence)/2
    return [float(np.quantile(vals, alpha)), float(np.quantile(vals, 1-alpha))]
