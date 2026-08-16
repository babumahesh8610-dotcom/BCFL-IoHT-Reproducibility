import argparse, json
from src.experiments import run_bcfl

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--dataset", default="wustl_ehms_2020")
    p.add_argument("--tag", default="bcfl")
    a = p.parse_args()
    run_dir, metrics = run_bcfl(a.config, a.dataset, a.tag)
    print(json.dumps({"run_dir":run_dir, "metrics":metrics}, indent=2))

if __name__ == "__main__":
    main()
