# PXD006939 HLA-I panels

Use the [shared workflow](../shared/README.md) to select cohorts, references and
predictions. [Evaluation methods](../../../docs/benchmark_methodology.md) define
mass matching, backbone recovery and paired motif populations.

## Render panels

```bash
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall --deleaked
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror --deleaked
```

`--deleaked` selects the MetaPTCM v0.8.3 construction-time holdout; omit it for the
complete reference. Length panels use 8–11 aa. Motif mirrors select alleles by
reference population size and pair eligible reference/prediction spectra.
`make_pxd6939_hla1_allele_length_recall.py` supplies shared attribution and layout.

`make -C experiments/immunopeptidomics/hla_1 figures VARIANT=--deleaked` renders
both producers. For the assembled species/HLA figure, use
`experiments.benchmark.compositing.render_benchmark`.

## Reference binder annotation

NetMHCpan-4.2 attributes each reference peptide to every genotype-compatible
allele with `%Rank_EL <= 2`; allele populations overlap. Install the licensed
predictor separately. `HLA_GT_ALLELE_BINDERS` selects the aggregate annotation.

```bash
uv run python -m alphanovo.cli.submit hla/alleles-i
uv run python -m alphanovo.cli.submit hla/merge-i --dependency ALLELE_ARRAY_ID
```

The array reads `alleles_pxd6939_hla1.txt`; the merge requires the complete array
to succeed. For individual alleles, use `materialize_hla1_gt_allele_binders build`
and `merge` with explicit input/output directories.

`hla/build-hdfs`, `hla/inference-i`, `hla/eval` and `hla/render-class-i` cover
HDF preparation, AlphaNovo inference, scoring and standalone rendering. Native
baseline preparation and execution live in the
[private HLA workflow](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition/hla).
