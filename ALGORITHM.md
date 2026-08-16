# Algorithm 1 — BCFL-IDS

**Input:** IoHT training data \(D\); clients \(C=\{C_1,\ldots,C_N\}\); communication rounds \(R\); local epochs \(E\); learning rate \(\eta\); number of clusters \(K\); sparsity \(s\); quantization bits \(b\); privacy parameters.

**Output:** Optimized global intrusion-detection model \(G^\*\); run metrics; integrity ledger.

```text
1:  Set deterministic seed and initialize global model G0
2:  Partition D across N IoHT clients according to the configured IID/non-IID rule
3:  For every client Ci, derive local class-distribution statistics
4:  Obtain residual-energy and communication-distance metadata for Ci
5:  Cluster clients into K groups using energy, distance and data-similarity descriptors
6:  Initialize content-addressed model storage and integrity ledger
7:  for federated round r = 1 ... R do
8:      if odd-even scheduling is enabled then
9:          if r is odd: A_r <- clients in odd-indexed clusters
10:         else:        A_r <- clients in even-indexed clusters
11:     else
12:         A_r <- all eligible clients
13:     end if
14:     Select the round aggregator using smooth weighted round-robin when required
15:     Broadcast G_{r-1} to every active client Ci in A_r
16:     for each active client Ci in parallel do
17:         Split local data into local-train and local-validation partitions
18:         Optionally rebalance local-train data
19:         Train local CNN for E epochs using Adam
20:         If DP is enabled, clip per-sample gradients and add calibrated Gaussian noise
21:         Compute local validation quality qi
22:         Form model update Delta_i <- G_i - G_{r-1}
23:         Clip Delta_i to the configured update norm
24:         If an adversarial experiment is active, transform malicious-client updates
25:         Sparsify Delta_i by retaining the configured top-magnitude fraction
26:         Quantize retained values to b-bit signed integers
27:         Serialize compressed update and compute SHA-256 digest h_i
28:         Store serialized update in the configured content-addressed store and obtain CID_i
29:         Register {round, client, CID_i, h_i, metadata} in the integrity ledger
30:         If HE is enabled, encrypt quantized update values before secure aggregation
31:     end for
32:     Verify every submitted CID/hash pair before aggregation
33:     Compute consistency scores for client updates
34:     Derive aggregation weight w_i from sample count, validation quality and consistency
35:     Aggregate updates using weighted FedAvg (homomorphically when HE mode is active)
36:     Dequantize/decompress the aggregated update
37:     Update global model G_r <- G_{r-1} + aggregate(Delta_i, w_i)
38:     Evaluate G_r on a validation monitor without modifying the global test set
39:     Register the global-model digest/CID for round r
40: end for
41: Evaluate G_R once on the untouched global test set
42: Compute Accuracy, Precision, Recall, F1, Specificity, MCC, AUROC, AUPRC and detection rate
43: Record communication, privacy, security and runtime statistics
44: Return G* <- G_R
```

## Implementation mapping

| Algorithm stage | Source |
|---|---|
| preprocessing | `src/data.py` |
| partitioning | `src/partition.py` |
| clustering/scheduling | `src/clustering.py` |
| CNN | `src/models.py` |
| local/federated optimization | `src/federated.py` |
| compression | `src/compression.py` |
| DP/HE | `src/privacy.py` |
| integrity ledger | `src/blockchain.py` |
| content-addressed storage/IPFS | `src/ipfs.py` |
| attack injection/robustness | `src/security.py` |
| evaluation | `src/metrics.py` |
| experiment orchestration | `src/experiments.py` |
