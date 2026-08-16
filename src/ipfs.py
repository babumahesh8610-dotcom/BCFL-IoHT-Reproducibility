from __future__ import annotations
from pathlib import Path
import hashlib, json
import requests

class LocalCAS:
    def __init__(self, directory):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def add_bytes(self, blob):
        cid = hashlib.sha256(blob).hexdigest()
        path = self.dir / cid
        if not path.exists():
            path.write_bytes(blob)
        return cid

    def get_bytes(self, cid):
        return (self.dir / cid).read_bytes()

    def verify(self, cid):
        blob = self.get_bytes(cid)
        return hashlib.sha256(blob).hexdigest() == cid

class IPFSHTTP:
    def __init__(self, api_url="http://127.0.0.1:5001"):
        self.api_url = api_url.rstrip("/")
    def add_bytes(self, blob):
        r = requests.post(self.api_url + "/api/v0/add", files={"file": ("update.bin", blob)}, timeout=60)
        r.raise_for_status()
        return r.json()["Hash"]
    def get_bytes(self, cid):
        r = requests.post(self.api_url + "/api/v0/cat", params={"arg": cid}, timeout=60)
        r.raise_for_status()
        return r.content
    def verify(self, cid):
        try:
            return len(self.get_bytes(cid)) > 0
        except Exception:
            return False

def build_store(cfg):
    backend = cfg.get("backend", "local")
    if backend == "ipfs":
        return IPFSHTTP(cfg.get("api_url", "http://127.0.0.1:5001"))
    return LocalCAS(cfg.get("cas_dir", "outputs/cas"))
