# PXD006939 HLA-I benchmark panels

This directory supports the PXD006939 HLA-I reference/holdout benchmark and its current length,
reference-backbone recovery, and motif panels. Complete-input inference and campaign preparation
are coordinated by the parent immunopeptidomics workflow. Reference and prediction directories
come from the shared campaign registry; declared input inventories define the supplied spectra.

## Panel producers

- `make_pxd6939_hla1_length_recall.py` computes PTM-aware peptide recall and precision for exact
  lengths 8–11, reference-backbone recovery, and the best-powered A/B/C motif tile. A missing or
  invalid emission remains a miss in the frozen labelled-cohort recall denominator.
- `make_pxd6939_hla1_motif_mirror.py` compares search and de novo motifs on independently retained
  and strictly paired populations. The current figure renderer imports this producer directly.
  Predictor-conditioned motif plausibility is not a correctness endpoint.
- `make_pxd6939_hla1_allele_length_recall.py` is a support module only: it retains allele attribution
  and facet layout used by the motif producer, not a separate allele-length plotting command.

Run from the repository root:

```bash
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall --deleaked
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror --deleaked
```

Omit `--deleaked` for the full reference. The holdout is the strict MetaPTCM v0.8.3
construction-time holdout. `make -C experiments/immunopeptidomics/hla_1 figures` renders both
standalone producers; `VARIANT=--deleaked` selects the holdout. For the assembled current figure,
use the parent `render_benchmark` workflow.

## Required NetMHCpan annotation

`materialize_hla1_gt_allele_binders.py` persists `(allele, peptide)` reference membership for the
motif panels. A peptide is attributed to every carried allele for which NetMHCpan-4.2 predicts
`%Rank_EL <= 2`; these populations overlap. The shared `binder_by_allele` module supplies the
licensed NetMHCpan integration. `HLA_GT_ALLELE_BINDERS` can select an explicit aggregate.

```bash
uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_gt_allele_binders build \
    --allele 'A*02:01' --out-dir "$BENCH/gt_allele_binders"
uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_gt_allele_binders merge \
    --in-dir "$BENCH/gt_allele_binders"
```

`hla1_gt_allele_binders.sbatch` supplies the allele array from `alleles_pxd6939_hla1.txt`.
Run `merge` after all array tasks succeed to produce the aggregate consumed by the panels.

## Inference and adaptation support

- `pxd6939_hla1_build_hdfs.sbatch` builds inference HDFs from the PXD006939 mzML inputs through
  the shared class-II HDF converter.
- `pxd6939_hla1_alphanovo.sbatch` runs AlphaNovo over the declared raw-file list.
- `finalize_pxd6939_hla1.sbatch` adapts external model outputs and scores PTM-aware reference recall.
- `rnova_hla1_step6.sbatch` adapts all raw stage-five RNovA peptides and evaluates them without a
  final peptide-FDR selection.
- `render_pxd6939_hla1.sbatch` renders the retained standalone length and motif producers.

SLURM paths and resource settings are cluster-specific. Campaign manifests and frozen cohorts,
not historical directory names, determine the scientific input population. Archived workflows
and existing output artifacts are not inputs to these retained producers.
