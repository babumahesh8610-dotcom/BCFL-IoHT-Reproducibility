from pathlib import Path
import sys, compileall, importlib
import yaml

REQUIRED = [
    "README.md","requirements.txt","config.yaml","ALGORITHM.md",
    "REPRODUCIBILITY.md","EXPERIMENTAL_PROTOCOL.md","benchmark_registry.csv",
    "src/data.py","src/federated.py","src/compression.py","src/metrics.py"
]

def main():
    missing = [p for p in REQUIRED if not Path(p).exists()]
    if missing:
        print("Missing required files:", missing); return 2
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    assert cfg["federated"]["clients"] >= 2
    assert 0 <= cfg["compression"]["sparsity"] < 1
    ok = compileall.compile_dir("src", quiet=1)
    print("Python source compilation:", "PASS" if ok else "FAIL")
    print("Repository structure:", "PASS")
    for dname, dcfg in cfg["datasets"].items():
        p = Path(dcfg["path"])
        print(f"Dataset {dname:20s}:", "PRESENT" if p.exists() else "not present (expected before real run)")
    print("No LICENSE file:", "PASS" if not Path("LICENSE").exists() else "FAIL")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
