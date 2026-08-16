from pathlib import Path
import sys, yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from download_data import make_demo
from src.experiments import run_bcfl

def test_end_to_end_smoke(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Copy only runtime config semantics into temporary directory.
    p = make_demo(Path("data/demo_ioht.csv"), 11)
    cfg = {
      "experiment":{"seed":11,"deterministic":True,"output_dir":"outputs","device":"cpu"},
      "datasets":{"demo":{"path":str(p),"target":"Label","positive_labels":[1,"1"]}},
      "preprocessing":{"test_size":0.3,"scaler":"standard","oversample_training":False,
                       "drop_duplicates":True,"drop_missing_target":True},
      "model":{"architecture":"tabular_cnn","hidden_channels":8,"dropout":0.1,
               "learning_rate":0.001,"weight_decay":0.0},
      "federated":{"clients":4,"rounds":2,"local_epochs":1,"batch_size":256,
                   "aggregation":"quality_weighted_fedavg","min_clients_per_round":2},
      "partition":{"type":"dirichlet","dirichlet_alpha":1.0,"min_samples_per_client":10},
      "clustering":{"enabled":True,"n_clusters":2,"odd_even_schedule":True,
                    "energy_weight":0.4,"distance_weight":0.35,"similarity_weight":0.25,
                    "device_metadata_csv":None},
      "compression":{"enabled":True,"sparsity":0.5,"quantization_bits":8},
      "privacy":{"differential_privacy":{"enabled":False,"delta":1e-5},
                 "homomorphic_encryption":{"enabled":False}},
      "security":{"robust_weighting":True,"update_clip_norm":10.0,
                  "inconsistency_temperature":2.0,"malicious_fraction":0.0,
                  "attack":"none","attack_scale":5.0},
      "blockchain":{"backend":"local","ledger_path":"outputs/ledger.jsonl"},
      "ipfs":{"backend":"local","cas_dir":"outputs/cas"},
      "evaluation":{"bootstrap_samples":10,"confidence_level":0.95,
                    "shap_enabled":False,"threshold":0.5}
    }
    Path("config.yaml").write_text(yaml.safe_dump(cfg))
    run_dir, metrics = run_bcfl("config.yaml","demo","test")
    assert Path(run_dir,"metrics.json").exists()
    assert 0 <= metrics["accuracy"] <= 1
