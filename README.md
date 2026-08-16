# BCFL-IoHT Reproducibility

Reproducibility package for the study **Federated Learning–Enabled Intrusion Detection System for IoHT with Enhanced Privacy Preservation**.

The repository implements the methodological core described in the manuscript:

- WUSTL-EHMS-2020 and ECU-IoHT preprocessing
- reproducible IID and Dirichlet non-IID client partitioning
- energy/distance/data-similarity client clustering
- odd-even cluster participation scheduling
- local CNN-based intrusion detection
- weighted federated averaging
- sparse top-k model-update compression
- low-bit uniform quantization
- optional differential privacy (Opacus)
- optional Paillier additive-homomorphic secure aggregation
- blockchain-style integrity ledger plus optional Web3 registration
- IPFS-compatible content-addressed model storage
- malicious-client/poisoning experiments
- SHAP explainability
- centralized, FedAvg, and recent-literature comparison workflows
- ablation and communication-overhead studies

## Repository policy

This repository intentionally contains **no LICENSE file**. No DOI is claimed in this version. Before final journal submission, archive the exact reviewed release in a DOI-assigning repository such as Zenodo and insert the resulting DOI in the manuscript's Code Availability section.

## Quick start

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows
# .venv\Scripts\activate

pip install -r requirements.txt
python validate_reproducibility.py
```

Place the datasets under:

```text
data/
├── wustl_ehms_2020.csv
└── ecu_ioht.csv
```

or set their locations in `config.yaml`.

Run a complete experiment:

```bash
python run_bcfl.py --config config.yaml --dataset wustl_ehms_2020
python run_bcfl.py --config config.yaml --dataset ecu_ioht
```

Run baselines and ablations:

```bash
python run_baselines.py --config config.yaml --dataset wustl_ehms_2020
python run_ablation.py --config config.yaml --dataset wustl_ehms_2020
```

Generate paper-facing tables:

```bash
python generate_manuscript_tables.py
```

Execute the full reproducibility workflow:

```bash
python reproduce_all.py --config config.yaml
```

## Smoke-test mode

A deterministic synthetic binary-classification dataset is available strictly for installation validation and unit tests:

```bash
python download_data.py --make-demo
python run_bcfl.py --config config.yaml --dataset demo
```

**Demo outputs are not manuscript evidence and must never be reported as experimental results.**

## Output structure

Runtime outputs are created automatically in `outputs/`:

```text
outputs/
├── runs/
├── tables/
├── figures/
├── ledgers/
├── cas/
└── manifests/
```

Generated outputs are ignored by Git. This keeps the DOI release lightweight while preserving scripts that reconstruct the results.

## Reproducibility safeguards

The implementation applies the following safeguards.

1. Train/test separation occurs before model fitting or resampling.
2. Numerical preprocessing is fitted on the training partition only.
3. Oversampling is restricted to training data.
4. Random sources are seeded.
5. Each run stores its configuration and environment manifest.
6. Literature-reported values are explicitly marked as `literature_reported`.
7. Experimental outputs are generated from execution and are never hard-coded.
8. Communication cost is reported in bytes, not qualitative labels.
9. DP runs report epsilon/delta when Opacus accounting is enabled.
10. Blockchain/IPFS integrity tests verify model-update hashes.

## Dataset note

The code does not redistribute WUSTL-EHMS-2020 or ECU-IoHT. `download_data.py` validates user-provided copies and can print the expected placement paths. See `DATA_AVAILABILITY.md`.

## Manuscript consistency note

The repository follows the integrated BCFL workflow: odd-even clustered client selection, local training, compression, privacy protection, integrity registration, decentralized content-addressed storage, and weighted aggregation. It deliberately avoids reducing the proposed method to ordinary server-based FedAvg.

See `ALGORITHM.md`, `EXPERIMENTAL_PROTOCOL.md`, and `REPRODUCIBILITY.md` before running final experiments.
