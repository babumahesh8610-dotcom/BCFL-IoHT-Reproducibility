# Data Availability

The implementation is designed for the two public IoHT intrusion-detection datasets used by the manuscript:

1. **WUSTL-EHMS-2020**
2. **ECU-IoHT**

The repository does not redistribute third-party datasets. Users should obtain the datasets from their official/public distribution sources and place the CSV files at the paths configured in `config.yaml`.

Recommended local layout:

```text
data/
├── wustl_ehms_2020.csv
└── ecu_ioht.csv
```

Run:

```bash
python download_data.py --check
```

to print file presence, SHA-256 digests, record counts, column counts, duplicate counts, missing-value counts, and likely target columns.

Dataset hashes are written to each experiment manifest so that a published run can be traced to the exact local dataset copy used.

No generated demo data are used for manuscript claims.
