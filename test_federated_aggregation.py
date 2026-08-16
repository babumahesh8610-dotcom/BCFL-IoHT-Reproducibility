from pathlib import Path
import sys, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.federated import aggregate_updates

def test_weighted_aggregation_shape():
    u = [torch.ones(10), torch.ones(10)*2]
    agg, w, c = aggregate_updates(u, [100,50], [0.9,0.8], robust=False)
    assert agg.shape[0] == 10
    assert abs(float(w.sum()) - 1.0) < 1e-9
    assert (agg > 1).all() and (agg < 2).all()
