# PXD006939 HLA benchmark

The benchmark uses the Chong-2018 PXD006939 search reproduction for both HLA classes. The complete
reproduction contains 97 runs and 1,435,658 PSMs at 1% FDR:

- source: `/fs/pool/pool-mann-projects/Lebedev/immunopeptidomics/benchmarking`
- class I: 54 runs / 957,626 PSMs
- class II: 43 runs / 478,032 PSMs

The canonical deleaked variant is the strict MetaPTCM v0.8.3 10% holdout:

- source: `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/PXD006939_deleaked`
- class I: 54 runs / 94,523 PSMs
- class II: 43 runs / 47,261 PSMs

The holdout was selected before training by I/L-collapsed peptide hash. It also removes a PSM when the
same `(raw_name, spec_idx)` entered training under another peptide. Its `README.md` records the complete
construction and verification provenance.

Build the ground-truth parquets:

```bash
# Complete search truth
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build

# Strict construction-time holdout used by every --deleaked PXD006939 panel
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build-deleaked
```

The heldout rows preserve the parent run name, `spec_idx`, peptide, and peaks. Predictions already
generated over those complete runs can therefore be reused and restricted by `(rawbase, scan)` during
evaluation; a different checkpoint still requires its own inference run.
