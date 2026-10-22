# PXD006939 references

[Dataset sources, search settings and holdout construction](../../../../docs/pxd006939_dataset.md)
are shared by both HLA classes. Build complete or held-out reference parquets:

```bash
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build-deleaked
```

The builder preserves reference chemistry and maps `scan = spec_idx + 1`.
Predictions over the same complete runs can be restricted to the holdout by
`(rawbase, scan)`. Changed inference inputs or checkpoints require new predictions.
