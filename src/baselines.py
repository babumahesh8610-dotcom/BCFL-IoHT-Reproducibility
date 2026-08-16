from __future__ import annotations
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from .metrics import binary_metrics

def run_sklearn_baselines(X_train, y_train, X_test, y_test, seed=42):
    models = {
        "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
        ),
        "mlp": MLPClassifier(hidden_layer_sizes=(128,64), max_iter=150, random_state=seed),
    }
    rows = []
    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(X_test)[:,1]
        else:
            score = model.decision_function(X_test)
            prob = 1/(1+np.exp(-score))
        m = binary_metrics(y_test, prob)
        m.update({"method":name, "fit_seconds":fit_s})
        rows.append(m)
    return rows
