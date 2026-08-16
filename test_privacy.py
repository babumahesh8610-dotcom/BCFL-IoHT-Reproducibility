from pathlib import Path
import sys, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.privacy import PaillierHE

def test_paillier_additive_sum():
    he = PaillierHE(512)
    a,_ = he.encrypt(np.array([1,2,3]))
    b,_ = he.encrypt(np.array([4,5,6]))
    s,_ = he.weighted_sum([a,b],[1,1])
    d,_ = he.decrypt(s)
    assert np.allclose(d, [5,7,9])
