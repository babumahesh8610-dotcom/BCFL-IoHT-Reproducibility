from __future__ import annotations
from pathlib import Path
import random, json, hashlib, platform, sys, subprocess
import numpy as np
import torch
import yaml

def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def save_yaml(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)

def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)

def seed_everything(seed=42, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False

def choose_device(spec="auto"):
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)

def sha256_file(path, block=1024*1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()

def state_dict_vector(state):
    return torch.cat([v.detach().cpu().reshape(-1).float() for v in state.values()])

def vector_to_state(vector, reference):
    out, pos = {}, 0
    for k, v in reference.items():
        n = v.numel()
        out[k] = vector[pos:pos+n].reshape(v.shape).to(dtype=v.dtype)
        pos += n
    if pos != vector.numel():
        raise ValueError("Vector length does not match model state")
    return out

def model_parameter_count(model):
    return sum(p.numel() for p in model.parameters())

def package_versions(names=("numpy","pandas","sklearn","torch","yaml","opacus","phe","shap")):
    versions = {}
    for name in names:
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[name] = "not-installed"
    return versions

def environment_manifest():
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
