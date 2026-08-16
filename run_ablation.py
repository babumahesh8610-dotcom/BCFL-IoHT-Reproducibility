import argparse, json
from pathlib import Path
import pandas as pd
from src.experiments import run_bcfl

ABLATIONS = {
    "full_bcfl": {},
    "no_compression": {"compression":{"enabled":False}},
    "no_odd_even": {"clustering":{"odd_even_schedule":False}},
    "no_robust_weighting": {"security":{"robust_weighting":False}},
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--dataset", default="wustl_ehms_2020")
    a = p.parse_args()
    rows = []
    for name, overrides in ABLATIONS.items():
        print("Running:", name)
        run_dir, m = run_bcfl(a.config, a.dataset, name, overrides)
        m["run_dir"] = run_dir
        rows.append(m)
    out = Path("outputs/tables"); out.mkdir(parents=True, exist_ok=True)
    path = out/f"ablation_{a.dataset}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("Saved:", path)

if __name__ == "__main__":
    main()
