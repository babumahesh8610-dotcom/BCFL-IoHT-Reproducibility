from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def permutation_fallback(model_predict, X, y, feature_names, out_dir, seed=42, max_rows=1000):
    from sklearn.inspection import permutation_importance
    # This fallback expects a sklearn-like estimator; provided for baseline models.
    r = permutation_importance(model_predict, X[:max_rows], y[:max_rows], n_repeats=5, random_state=seed)
    df = pd.DataFrame({"feature":feature_names, "importance":r.importances_mean}).sort_values(
        "importance", ascending=False)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out_dir)/"feature_importance.csv", index=False)
    return df

def shap_torch(model, X, feature_names, out_dir, max_background=100, max_explain=200):
    import shap
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    X = np.asarray(X, dtype=np.float32)
    bg = X[:min(max_background, len(X))]
    ex = X[:min(max_explain, len(X))]
    # KernelExplainer is model-agnostic and slower but avoids architecture assumptions.
    def f(z):
        import torch
        model.eval()
        with torch.no_grad():
            return torch.sigmoid(model(torch.tensor(z, dtype=torch.float32))).cpu().numpy()
    explainer = shap.KernelExplainer(f, bg)
    vals = explainer.shap_values(ex, nsamples=100)
    vals = np.asarray(vals)
    if vals.ndim > 2:
        vals = vals.squeeze()
    imp = np.mean(np.abs(vals), axis=0)
    df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": imp}).sort_values(
        "mean_abs_shap", ascending=False)
    df.to_csv(Path(out_dir)/"shap_feature_ranking.csv", index=False)
    return df
