from pathlib import Path
import sys, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.partition import make_partition

def test_dirichlet_partition():
    y = np.array([0]*800 + [1]*200)
    p = make_partition(y, 5, "dirichlet", 0.5, 3, 10)
    all_idx = np.concatenate(list(p.values()))
    assert len(all_idx) == len(y)
    assert len(np.unique(all_idx)) == len(y)
