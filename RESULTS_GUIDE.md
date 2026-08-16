# Results Guide

The repository does not manufacture manuscript numbers. Results are accepted into tables only when created by an experiment artifact or explicitly marked as literature-reported.

## Main result files

Each run writes:

```text
metrics.json
history.csv
communication.csv
client_assignments.csv
config_snapshot.yaml
manifest.json
```

## Manuscript tables

`generate_manuscript_tables.py` searches the run folders and produces:

- `main_results.csv`
- `ablation_results.csv`
- `communication_results.csv`
- `privacy_results.csv`
- `sota_comparison.csv`

## Important interpretation rule

Do not compare methods trained/tested on different datasets as though they were evaluated under an identical protocol. `sota_comparison.csv` preserves `dataset`, `setting`, and `result_type` columns specifically to prevent this error.

## Recent literature registry

`benchmark_registry.csv` contains recent source-verified examples that can be used in the editor-requested SOTA discussion. Values remain tagged `literature_reported`; they are not presented as reproduced results.

## Recommended final paper comparison

Use two blocks:

1. **Controlled baselines reproduced with this repository** under identical splits and seeds.
2. **Recent literature-reported methods** with dataset and source clearly stated.

This is stronger than a single table of uncited method names.
