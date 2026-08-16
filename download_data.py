import argparse
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

DATASETS = {
    "wustl_ehms_2020": Path("data/wustl_ehms_2020.csv"),
    "ecu_ioht": Path("data/ecu_ioht.csv"),
}

def sha256_file(path, block=1024*1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()

def inspect(path):
    df = pd.read_csv(path)
    likely = [c for c in df.columns if c.lower() in {
        "label","class","attack","attack_type","type","target","malicious"
    }]
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "likely_targets": likely,
    }

def make_demo(path=Path("data/demo_ioht.csv"), seed=42):
    path.parent.mkdir(parents=True, exist_ok=True)
    X, y = make_classification(
        n_samples=4000, n_features=24, n_informative=14, n_redundant=4,
        weights=[0.82,0.18], class_sep=1.4, random_state=seed
    )
    df = pd.DataFrame(X, columns=[f"f{i:02d}" for i in range(X.shape[1])])
    df["Label"] = y
    df.to_csv(path, index=False)
    return path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--make-demo", action="store_true")
    a = p.parse_args()
    if a.make_demo:
        path = make_demo()
        print("Created smoke-test dataset:", path)
        print(inspect(path))
    if a.check or not a.make_demo:
        for name, path in DATASETS.items():
            if path.exists():
                print(name, inspect(path))
            else:
                print(name, {"path": str(path), "status": "MISSING"})
                print("  Obtain the public dataset from its official distribution source and place it here.")

if __name__ == "__main__":
    main()
