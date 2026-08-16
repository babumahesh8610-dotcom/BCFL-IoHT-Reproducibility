from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from download_data import make_demo
from src.data import load_prepare

def test_data_split(tmp_path):
    p = make_demo(tmp_path/"demo.csv", 7)
    d = load_prepare(p, "Label", [1], test_size=0.3, seed=7)
    assert d.X_train.shape[0] + d.X_test.shape[0] == 4000
    assert d.X_train.shape[1] == d.X_test.shape[1]
    assert set(d.y_test.tolist()) == {0,1}
