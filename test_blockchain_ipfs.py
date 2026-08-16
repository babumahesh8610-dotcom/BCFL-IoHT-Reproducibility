from pathlib import Path
import sys, hashlib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ipfs import LocalCAS
from src.blockchain import LocalIntegrityLedger

def test_local_integrity(tmp_path):
    store = LocalCAS(tmp_path/"cas")
    ledger = LocalIntegrityLedger(tmp_path/"ledger.jsonl")
    blob = b"bcfl-model-update"
    cid = store.add_bytes(blob)
    dig = hashlib.sha256(blob).hexdigest()
    ledger.register(1, 0, cid, dig)
    assert store.verify(cid)
    assert ledger.verify_blob(store.get_bytes(cid), dig)
