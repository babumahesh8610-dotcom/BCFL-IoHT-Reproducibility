from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import RandomOverSampler

TARGET_CANDIDATES = [
    "label","class","attack","attack_type","type","target","malicious",
    "is_attack","binary_label"
]

@dataclass
class PreparedData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    target_column: str
    raw_train_indices: np.ndarray
    raw_test_indices: np.ndarray

def _resolve_target(df, target):
    if target and str(target).lower() != "auto":
        if target not in df.columns:
            raise KeyError(f"Configured target '{target}' not found. Columns={list(df.columns)}")
        return target
    lower = {c.lower(): c for c in df.columns}
    for c in TARGET_CANDIDATES:
        if c in lower:
            return lower[c]
    raise ValueError("Unable to infer target column. Set datasets.<name>.target in config.yaml.")

def _binarize(y, positive_labels):
    if pd.api.types.is_numeric_dtype(y):
        uniq = sorted(pd.Series(y).dropna().unique().tolist())
        if set(uniq).issubset({0, 1}):
            return y.astype(int).to_numpy()
    positives = {str(v).strip().lower() for v in positive_labels}
    benign_tokens = {"0","normal","benign","normal traffic","no attack"}
    def map_one(v):
        s = str(v).strip().lower()
        if s in positives:
            return 1
        if s in benign_tokens:
            return 0
        # For multiclass labels, anything not explicitly benign is treated as attack.
        return 1
    return y.map(map_one).astype(int).to_numpy()

def load_prepare(path, target="auto", positive_labels=(1,"attack","malicious","anomaly"),
                 test_size=0.30, seed=42, scaler="standard",
                 drop_duplicates=True, drop_missing_target=True):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    target_col = _resolve_target(df, target)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    if drop_missing_target:
        df = df[df[target_col].notna()].reset_index(drop=True)
    y = _binarize(df[target_col], positive_labels)
    X = df.drop(columns=[target_col])
    idx = np.arange(len(df))
    Xtr, Xte, ytr, yte, itr, ite = train_test_split(
        X, y, idx, test_size=test_size, stratify=y, random_state=seed
    )

    num = Xtr.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat = [c for c in Xtr.columns if c not in num]
    if scaler == "minmax":
        scaler_obj = MinMaxScaler()
    else:
        scaler_obj = StandardScaler()

    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", scaler_obj)
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    transformer = ColumnTransformer([
        ("num", num_pipe, num),
        ("cat", cat_pipe, cat),
    ], remainder="drop", verbose_feature_names_out=False)

    Xtr_t = transformer.fit_transform(Xtr).astype(np.float32)
    Xte_t = transformer.transform(Xte).astype(np.float32)
    try:
        names = transformer.get_feature_names_out().tolist()
    except Exception:
        names = [f"x{i}" for i in range(Xtr_t.shape[1])]
    return PreparedData(Xtr_t, ytr.astype(np.int64), Xte_t, yte.astype(np.int64),
                        names, target_col, itr, ite)

def oversample(X, y, seed=42):
    ros = RandomOverSampler(random_state=seed)
    X2, y2 = ros.fit_resample(X, y)
    return np.asarray(X2, dtype=np.float32), np.asarray(y2, dtype=np.int64)
