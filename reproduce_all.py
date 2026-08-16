import argparse, subprocess, sys
from pathlib import Path
from src.utils import load_config

def run(cmd, required=True):
    print("\n>>>", " ".join(cmd))
    p = subprocess.run(cmd)
    if required and p.returncode != 0:
        raise SystemExit(p.returncode)
    return p.returncode

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--datasets", nargs="*", default=["wustl_ehms_2020","ecu_ioht"])
    a = ap.parse_args()
    run([sys.executable, "validate_reproducibility.py"])
    cfg = load_config(a.config)
    completed = 0
    for ds in a.datasets:
        path = Path(cfg["datasets"][ds]["path"])
        if not path.exists():
            print(f"SKIP {ds}: missing {path}")
            continue
        run([sys.executable, "run_baselines.py","--config",a.config,"--dataset",ds])
        run([sys.executable, "run_bcfl.py","--config",a.config,"--dataset",ds])
        run([sys.executable, "run_ablation.py","--config",a.config,"--dataset",ds])
        completed += 1
    run([sys.executable, "run_sota_comparison.py"])
    run([sys.executable, "generate_manuscript_tables.py"])
    if completed == 0:
        print("\nNo real dataset was found. Place the datasets listed in DATA_AVAILABILITY.md and rerun.")
        return 3
    print("\nReproduction workflow completed for", completed, "dataset(s).")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
