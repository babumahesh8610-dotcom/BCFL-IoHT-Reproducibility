from pathlib import Path
import sys, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.compression import compress_vector, decompress_update

def test_compression():
    x = torch.linspace(-2, 2, 1000)
    c = compress_vector(x, sparsity=0.5, bits=8)
    y = decompress_update(c)
    assert y.shape == x.shape
    assert c.compressed_bytes < c.dense_bytes
    assert (y != 0).sum() <= 500
