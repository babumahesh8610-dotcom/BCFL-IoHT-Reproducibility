import argparse
from pathlib import Path
import pandas as pd
from src.utils import load_config, seed_everything
from src.data import load_prepare
from src.baselines import run_sklearn_baselines

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--dataset", default="wustl_ehms_2020")
    a = p.parse_args()
    cfg = load_config(a.config)
    seed = int(cfg["experiment"].get("seed",42)); seed_everything(seed)
    d = cfg["datasets"][a.dataset]; pp = cfg["preprocessing"]
    data = load_prepare(d["path"], d.get("target","auto"), d.get("positive_labels",[1,"attack"]),
                        pp.get("test_size",0.30), seed, pp.get("scaler","standard"))
    rows = run_sklearn_baselines(data.X_train, data.y_train, data.X_test, data.y_test, seed)
    out = Path(cfg["experiment"].get("output_dir","outputs"))/"tables"
    out.mkdir(parents=True, exist_ok=True)
    path = out/f"baselines_{a.dataset}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("Saved:", path)

if __name__ == "__main__":
    main()
