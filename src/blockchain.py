from __future__ import annotations
from pathlib import Path
import json, hashlib, time

class LocalIntegrityLedger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def digest(blob):
        return hashlib.sha256(blob).hexdigest()

    def register(self, round_idx, client_id, cid, digest, metadata=None, is_global=False):
        entry = {
            "round": int(round_idx),
            "client_id": str(client_id),
            "cid": str(cid),
            "digest": str(digest),
            "timestamp": time.time(),
            "is_global": bool(is_global),
            "metadata": metadata or {},
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def verify_blob(self, blob, expected_digest):
        return self.digest(blob) == expected_digest

class Web3Registry:
    def __init__(self, rpc_url, contract_address, abi):
        from web3 import Web3
        self.w3 = Web3(Web3.HTTPProvider(rpc_url))
        if not self.w3.is_connected():
            raise ConnectionError(f"Cannot connect to Web3 RPC: {rpc_url}")
        self.contract = self.w3.eth.contract(address=contract_address, abi=abi)

def build_ledger(cfg):
    backend = cfg.get("backend", "local")
    if backend != "local":
        raise NotImplementedError(
            "The portable runner uses the local append-only integrity ledger. "
            "Deploy BCFLRegistry.sol and connect with Web3 for on-chain experiments."
        )
    return LocalIntegrityLedger(cfg.get("ledger_path", "outputs/ledgers/bcfl_ledger.jsonl"))
