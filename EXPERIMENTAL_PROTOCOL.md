# Experimental Protocol

## Primary datasets

- WUSTL-EHMS-2020
- ECU-IoHT

## Primary task

Binary intrusion detection:

- 0: benign/normal
- 1: attack/malicious

If a dataset contains multiclass attack labels, preprocessing maps benign traffic to 0 and all attack categories to 1 for the primary manuscript experiment. Multiclass extensions should be reported separately.

## Preprocessing

1. Load a local verified dataset copy.
2. Remove duplicate rows if enabled.
3. Remove samples with missing target labels.
4. Split global train/test data using a stratified 70/30 split.
5. Infer numerical and categorical input columns from the training split.
6. Fit categorical encoding and scaling on training data only.
7. Transform train/test using the fitted preprocessing pipeline.
8. Partition only the training set among federated clients.
9. Apply client-local oversampling after partitioning.
10. Keep the global test set untouched until evaluation.

## Federated training

Main recommended setting:

- 10 clients
- Dirichlet alpha = 0.5
- 4 clusters
- 20 communication rounds
- 3 local epochs
- batch size 128
- Adam optimizer
- weighted FedAvg
- alternating odd/even cluster participation
- sparse top-k compression
- 8-bit quantization

These are configurable reconstruction values unless backed by an original experiment log.

## Odd-even scheduling

Clients are grouped into clusters using normalized residual energy, distance to base station, and local class-distribution similarity. Odd-indexed clusters participate during odd rounds; even-indexed clusters participate during even rounds. A minimum-client fallback prevents empty rounds.

## Baselines

Run under the same train/test split and seed:

1. Logistic regression
2. Random forest
3. MLP
4. Centralized CNN
5. Vanilla federated CNN with FedAvg
6. Proposed BCFL

## Ablation

The ablation script evaluates:

- full BCFL
- without sparse quantization
- without odd-even scheduling
- without robust weighting
- without differential privacy (when DP is enabled in the full setting)
- without HE (when HE is enabled in the full setting)
- local integrity ledger disabled

## Robustness

Supported malicious-client attacks:

- sign flipping
- scaling
- Gaussian update perturbation

Report performance versus malicious-client fraction and include both standard FedAvg and robust-weighted aggregation.

## Metrics

At minimum:

- accuracy
- precision
- recall
- F1-score
- specificity
- balanced accuracy
- MCC
- AUROC
- AUPRC
- detection rate
- false-positive rate

Communication metrics:

- dense model bytes
- compressed bytes
- bytes/client/round
- cumulative transmitted bytes
- compression ratio

Privacy metrics:

- epsilon
- delta
- HE encrypt/aggregate/decrypt time

## Statistical reporting

Repeated-seed experiments are preferred. Report mean, standard deviation, and bootstrap 95% confidence intervals when computationally feasible.
