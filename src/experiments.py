from __future__ import annotations
from pathlib import Path
from copy import deepcopy
from datetime import datetime, timezone
import json, time, hashlib
import numpy as np
import pandas as pd
import torch

from .utils import (
    load_config, seed_everything, choose_device, sha256_file, state_dict_vector,
    model_parameter_count, environment_manifest, save_json, save_yaml
)
from .data import load_prepare
from .partition import make_partition
from .clustering import cluster_clients, active_clients, SmoothWeightedRoundRobin
from .models import build_model
from .federated import local_train, predict_proba, aggregate_updates, apply_update
from .compression import compress_vector, decompress_update, serialize_update
from .blockchain import build_ledger
from .ipfs import build_store
from .security import clip_update, poison_update
from .metrics import binary_metrics, bootstrap_ci

def _run_dir(base, dataset, tag):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    p = Path(base)/"runs"/f"{stamp}_{dataset}_{tag}"
    p.mkdir(parents=True, exist_ok=False)
    return p

def run_bcfl(config_path="config.yaml", dataset="wustl_ehms_2020", tag="bcfl", overrides=None):
    cfg = load_config(config_path)
    if overrides:
        # simple top-level nested update used by ablation runner
        for section, values in overrides.items():
            cfg.setdefault(section, {}).update(values)

    seed = int(cfg["experiment"].get("seed",42))
    seed_everything(seed, cfg["experiment"].get("deterministic",True))
    device = choose_device(cfg["experiment"].get("device","auto"))
    dcfg = cfg["datasets"][dataset]
    pcfg = cfg["preprocessing"]

    data = load_prepare(
        dcfg["path"], dcfg.get("target","auto"), dcfg.get("positive_labels",[1,"attack"]),
        pcfg.get("test_size",0.30), seed, pcfg.get("scaler","standard"),
        pcfg.get("drop_duplicates",True), pcfg.get("drop_missing_target",True)
    )

    fcfg = cfg["federated"]; partcfg = cfg["partition"]; ccfg = cfg["clustering"]
    parts = make_partition(
        data.y_train, int(fcfg["clients"]), partcfg.get("type","dirichlet"),
        float(partcfg.get("dirichlet_alpha",0.5)), seed,
        int(partcfg.get("min_samples_per_client",20))
    )
    clusters = cluster_clients(
        parts, data.y_train, int(ccfg.get("n_clusters",4)), seed,
        ccfg.get("device_metadata_csv"),
        ccfg.get("energy_weight",0.4), ccfg.get("distance_weight",0.35),
        ccfg.get("similarity_weight",0.25)
    )

    model = build_model(cfg["model"], data.X_train.shape[1]).to(device)
    ledger = build_ledger(cfg["blockchain"])
    store = build_store(cfg["ipfs"])
    sched = SmoothWeightedRoundRobin(sorted(parts))

    run_dir = _run_dir(cfg["experiment"].get("output_dir","outputs"), dataset, tag)
    save_yaml(cfg, run_dir/"config_snapshot.yaml")
    clusters.to_csv(run_dir/"client_assignments.csv", index=False)

    history, comm_rows = [], []
    he_eps = []
    sec = cfg["security"]; comp = cfg["compression"]; pp = cfg["privacy"]

    for r in range(1, int(fcfg["rounds"])+1):
        act = active_clients(clusters, r, bool(ccfg.get("odd_even_schedule",True)))
        if len(act) < int(fcfg.get("min_clients_per_round",2)):
            act = sorted(parts)[:int(fcfg.get("min_clients_per_round",2))]
        aggregator = sched.next()

        ref_state = deepcopy(model.state_dict())
        ref_vec = state_dict_vector(ref_state)
        updates, counts, qualities = [], [], []
        round_bytes_dense = 0
        round_bytes_compressed = 0

        malicious_n = int(round(len(act) * float(sec.get("malicious_fraction",0.0))))
        malicious_ids = set(sorted(act)[:malicious_n])

        for cid in act:
            idx = parts[cid]
            local_state, quality, eps = local_train(
                model, data.X_train[idx], data.y_train[idx], cfg["model"], fcfg, pp,
                seed + r*1000 + cid, device, pcfg.get("oversample_training",True)
            )
            local_vec = state_dict_vector(local_state)
            upd = clip_update(local_vec - ref_vec, float(sec.get("update_clip_norm",10.0)))
            if cid in malicious_ids:
                upd = poison_update(upd, sec.get("attack","none"),
                                    sec.get("attack_scale",5.0), seed+r+cid)

            if comp.get("enabled",True):
                cu = compress_vector(upd, float(comp.get("sparsity",0.5)), int(comp.get("quantization_bits",8)))
                blob = serialize_update(cu)
                restored = decompress_update(cu)
                dense_b, compressed_b = cu.dense_bytes, len(blob)
            else:
                arr = upd.cpu().numpy().astype(np.float32)
                blob = arr.tobytes()
                restored = upd.cpu()
                dense_b = compressed_b = len(blob)

            cid_hash = store.add_bytes(blob)
            digest = hashlib.sha256(blob).hexdigest()
            ledger.register(r, cid, cid_hash, digest, {
                "samples": int(len(idx)),
                "quality": float(quality),
                "aggregator": int(aggregator),
                "compressed_bytes": int(compressed_b),
                "dense_bytes": int(dense_b)
            })
            if not store.verify(cid_hash) or not ledger.verify_blob(store.get_bytes(cid_hash), digest):
                raise RuntimeError("Integrity verification failed")

            updates.append(restored.float())
            counts.append(len(idx))
            qualities.append(quality)
            round_bytes_dense += dense_b
            round_bytes_compressed += compressed_b
            if eps is not None:
                he_eps.append(eps)

        agg, weights, consistency = aggregate_updates(
            updates, counts, qualities, bool(sec.get("robust_weighting",True)),
            float(sec.get("inconsistency_temperature",2.0))
        )
        model = apply_update(model, agg.to(device))
        prob = predict_proba(model, data.X_test, device)
        m = binary_metrics(data.y_test, prob, float(cfg["evaluation"].get("threshold",0.5)))
        m.update({
            "round": r, "active_clients": len(act), "aggregator": aggregator,
            "mean_quality": float(np.mean(qualities)),
            "dense_bytes": int(round_bytes_dense),
            "transmitted_bytes": int(round_bytes_compressed),
            "compression_ratio": float(round_bytes_compressed/max(round_bytes_dense,1))
        })
        history.append(m)
        comm_rows.append({
            "round":r, "active_clients":len(act), "dense_bytes":round_bytes_dense,
            "transmitted_bytes":round_bytes_compressed,
            "reduction_percent":100*(1-round_bytes_compressed/max(round_bytes_dense,1))
        })

    prob = predict_proba(model, data.X_test, device)
    final = binary_metrics(data.y_test, prob, float(cfg["evaluation"].get("threshold",0.5)))
    final["f1_ci95"] = bootstrap_ci(
        data.y_test, prob, "f1",
        int(cfg["evaluation"].get("bootstrap_samples",200)),
        float(cfg["evaluation"].get("confidence_level",0.95)), seed
    )
    final["parameter_count"] = model_parameter_count(model)
    final["dataset"] = dataset
    final["method"] = tag
    final["dp_epsilon_max_observed"] = max(he_eps) if he_eps else None
    final["dp_delta"] = pp.get("differential_privacy",{}).get("delta") if he_eps else None

    pd.DataFrame(history).to_csv(run_dir/"history.csv", index=False)
    pd.DataFrame(comm_rows).to_csv(run_dir/"communication.csv", index=False)
    save_json(final, run_dir/"metrics.json")
    torch.save(model.state_dict(), run_dir/"global_model.pt")

    manifest = {
        "dataset": dataset,
        "dataset_path": dcfg["path"],
        "dataset_sha256": sha256_file(dcfg["path"]),
        "rows_train": len(data.y_train), "rows_test": len(data.y_test),
        "features_after_preprocessing": data.X_train.shape[1],
        "target_column": data.target_column,
        "seed": seed,
        "environment": environment_manifest(),
        "run_dir": str(run_dir),
    }
    save_json(manifest, run_dir/"manifest.json")
    return str(run_dir), final
