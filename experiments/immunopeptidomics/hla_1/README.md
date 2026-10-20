# PXD006939 HLA-I benchmark panels

This directory produces PXD006939 HLA-I length, reference-backbone recovery and motif panels.
The parent immunopeptidomics workflow prepares campaigns and inference inputs. The shared campaign
registry sets reference and prediction directories; input inventories record the supplied spectra.

## Panel producers

- `make_pxd6939_hla1_length_recall.py` computes PTM-aware peptide recall and precision for exact
  lengths 8–11, reference-backbone recovery, and an A/B/C motif tile using the allele with the most
  attributed reference nine-mer PSMs at each locus. Missing or invalid emissions count as recall
  misses across the frozen labelled cohort.
- `make_pxd6939_hla1_motif_mirror.py` compares search and de novo motifs on independently retained
  and paired populations. The figure renderer imports this producer directly. Motif agreement
  describes binding-predictor plausibility; sequencing correctness is scored separately. Top-locus
  mirrors use vertical facets. Atlas columns account for rendered titles and y-axis labels, and
  oversized atlases split into height-bounded stacks with one population receipt for every allele.
- `make_pxd6939_hla1_allele_length_recall.py` supplies allele attribution and facet layout to the
  motif producer. It has no separate plotting command.

Run from the repository root:

```bash
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall --deleaked
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror --deleaked
```

Omit `--deleaked` for the full reference. The holdout is the strict MetaPTCM v0.8.3
construction-time holdout. `make -C experiments/immunopeptidomics/hla_1 figures` renders both
standalone producers; `VARIANT=--deleaked` selects the holdout. For the assembled figure,
use the parent `render_benchmark` workflow.

## Required NetMHCpan annotation

`materialize_hla1_gt_allele_binders.py` persists `(allele, peptide)` reference membership for the
motif panels. A peptide is attributed to every allele in the sample's genotype for which NetMHCpan-4.2 predicts
`%Rank_EL <= 2`; these populations overlap. The shared `binder_by_allele` module supplies the
licensed NetMHCpan integration. `HLA_GT_ALLELE_BINDERS` can select an explicit aggregate.

```bash
uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_gt_allele_binders build \
    --allele 'A*02:01' --out-dir "$BENCH/gt_allele_binders"
uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_gt_allele_binders merge \
    --in-dir "$BENCH/gt_allele_binders"
```

`hla/alleles-i` derives its array from `alleles_pxd6939_hla1.txt`. Submit the merge with an
`afterok` dependency on the complete array so it cannot read incomplete allele results:

```bash
uv run python -m alphanovo.cli.submit hla/alleles-i
uv run python -m alphanovo.cli.submit hla/merge-i --dependency ALLELE_ARRAY_ID
```

## Inference and adaptation support

- `hla/build-hdfs` builds inference HDFs from the PXD006939 mzML inputs through
  the shared class-II HDF converter.
- `hla/inference-i` runs AlphaNovo over the declared raw-file list, staging each HDF privately.
- `hla/finalize-i` adapts external model outputs and scores PTM-aware reference recall.
- `hla/finalize-rnova-i` adapts all raw stage-five RNovA peptides and evaluates them without a
  final peptide-FDR selection.
- `hla/render-class-i` renders the standalone length and motif producers.

Invoke these names with `uv run python -m alphanovo.cli.submit WORKFLOW`. Chain `hla/inference-i`
after `hla/build-hdfs` with `--dependency HDF_JOB_ID`. `hla/inference` retains the historical
PXD006939 HDF-directory inference workflow; checkpoints and input directories are explicit recipe
options. Append `-- --cohort /path/to/input_cohort.json` to a finalizer to select a cohort explicitly;
`COHORT_PATH` also remains supported.

SLURM paths and resource settings are cluster-specific. Campaign manifests and frozen cohorts
define the input population. Regeneration uses the inputs declared there; archived workflows
and outputs are excluded.
