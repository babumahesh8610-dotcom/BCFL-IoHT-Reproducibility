from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch

@dataclass
class CompressedUpdate:
    indices: np.ndarray
    qvalues: np.ndarray
    scale: float
    length: int
    bits: int
    dense_bytes: int
    compressed_bytes: int

def compress_vector(vector, sparsity=0.5, bits=8):
    x = vector.detach().cpu().numpy().astype(np.float32)
    n = len(x)
    keep = max(1, int(round(n * (1.0 - sparsity))))
    if keep >= n:
        idx = np.arange(n)
    else:
        idx = np.argpartition(np.abs(x), -keep)[-keep:]
        idx.sort()
    vals = x[idx]
    qmax = (2 ** (bits - 1)) - 1
    maxabs = float(np.max(np.abs(vals))) if len(vals) else 0.0
    scale = max(maxabs / max(qmax, 1), 1e-12)
    q = np.clip(np.rint(vals / scale), -qmax, qmax).astype(np.int16 if bits > 8 else np.int8)
    index_bytes = idx.astype(np.int32).nbytes
    q_bytes = q.nbytes
    header_bytes = 8 + 8 + 4 + 4
    return CompressedUpdate(
        idx.astype(np.int32), q, scale, n, bits,
        dense_bytes=x.nbytes,
        compressed_bytes=index_bytes + q_bytes + header_bytes
    )

def decompress_update(c):
    out = np.zeros(c.length, dtype=np.float32)
    out[c.indices] = c.qvalues.astype(np.float32) * float(c.scale)
    return torch.from_numpy(out)

def serialize_update(c):
    import io
    bio = io.BytesIO()
    np.savez_compressed(
        bio, indices=c.indices, qvalues=c.qvalues, scale=np.array([c.scale]),
        length=np.array([c.length]), bits=np.array([c.bits])
    )
    return bio.getvalue()

def deserialize_update(blob):
    import io
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        idx = z["indices"]; q = z["qvalues"]
        scale = float(z["scale"][0]); length = int(z["length"][0]); bits = int(z["bits"][0])
    dense_bytes = length * 4
    return CompressedUpdate(idx, q, scale, length, bits, dense_bytes, len(blob))
