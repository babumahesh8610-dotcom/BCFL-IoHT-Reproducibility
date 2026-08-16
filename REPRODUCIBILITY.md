# Reproducibility Specification

## Fixed run record

Every experiment writes a machine-readable manifest containing:

- UTC timestamp
- random seed
- Python version
- package versions
- selected dataset
- dataset SHA-256
- row/column count
- target column
- preprocessing choices
- client count
- client partition rule and Dirichlet alpha
- cluster count
- federated rounds
- local epochs
- learning rate
- batch size
- sparsity and quantization bits
- DP configuration
- HE configuration
- aggregation rule
- attack configuration
- model parameter count

## Reconstructed parameters

Some implementation-level details are not completely specified by the manuscript. Such values are exposed in `config.yaml` rather than silently fixed in source code. Examples include the exact Dirichlet alpha, number of federated clients, cluster count, local epochs, sparsity ratio, quantization bit-width, optimizer settings, and device-energy/geometry metadata.

If an original experiment log becomes available, update only `config.yaml` and preserve the old configuration in the archived run folder.

## Data leakage prevention

Data are split before training transformations. Encoders/scalers are fitted using training data only. Oversampling is performed only on the training partition. Validation data used for quality-aware aggregation are local client holdouts derived from client training partitions and never the global test set.

## Standardization

The implementation uses `StandardScaler` when `scaler: standard`. StandardScaler performs zero-mean/unit-variance standardization; it does not map features to [0,1]. Use `scaler: minmax` only when bounded [0,1] scaling is required.

## Federated non-IID protocol

Dirichlet label-skew partitioning is controlled by:

```yaml
partition:
  type: dirichlet
  dirichlet_alpha: 0.5
```

Recommended sensitivity values are 10.0, 1.0, 0.5, and 0.1.

## Device metadata

If real IoHT node-energy and geometry metadata are available, provide a CSV with:

```text
client_id,residual_energy,distance_to_bs
```

and set `clustering.device_metadata_csv`.

When no such file is available, deterministic pseudo-device metadata are generated solely to instantiate the manuscript's clustering/scheduling mechanism. Any publication using those values must describe them as modeled node metadata rather than measured clinical-device telemetry.

## Privacy

Differential privacy uses Opacus when enabled. The run records the final epsilon returned by the privacy accountant for the configured delta.

Paillier additive homomorphic encryption is available for secure aggregation experiments. Because public-key HE is expensive for neural parameter vectors, it is disabled by default and should be activated for explicitly reported privacy/overhead experiments.

## Integrity and decentralized storage

The default `local` backend provides deterministic content-addressed storage and an append-only hash ledger so the entire pipeline can be reproduced without external services. Optional Web3/IPFS backends can connect to a local Ethereum-compatible node and IPFS daemon.

The local backend is an experimental reproducibility substitute for infrastructure services; it must not be described as an on-chain deployment.

## Reported numbers

No manuscript performance number is hard-coded into training scripts. Tables are generated from run artifacts. Literature values in `benchmark_registry.csv` are marked `literature_reported` and are never merged with reproduced metrics without a source-type field.
