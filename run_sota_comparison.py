import argparse
from pathlib import Path
import pandas as pd

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--registry", default="benchmark_registry.csv")
    p.add_argument("--dataset", default=None)
    a = p.parse_args()
    df = pd.read_csv(a.registry)
    if a.dataset:
        df = df[df["dataset"].str.lower() == a.dataset.lower()]
    cols = ["method","year","dataset","setting","accuracy","f1","auc","privacy","result_type","doi"]
    print(df[cols].to_string(index=False))
    out = Path("outputs/tables"); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out/"sota_literature_registry.csv", index=False)
    print("\nAll rows above are literature-reported, not reproduced by this repository.")

if __name__ == "__main__":
    main()
