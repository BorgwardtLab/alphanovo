# PXD006939 HLA-II panels

Use the [shared workflow](../shared/README.md) to select cohorts, references and
predictions. [Evaluation methods](../../../docs/benchmark_methodology.md) define
mass matching, backbone recovery and paired motif populations.

## Render panels

```bash
uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall --deleaked
uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror --help
```

`--deleaked` selects the MetaPTCM v0.8.3 construction-time holdout. Length panels
report recall, precision and reference-backbone recovery. Motif mirrors pair
spectra with usable NetMHCIIpan cores, retaining the nine-residue core and three
observed residues per flank. Missing predictions, nonbinders and unusable cores
remain counted. Oversized atlases split into height-bounded files.

For the assembled species/HLA figure, use
`experiments.benchmark.compositing.render_benchmark`.

## Binding cores

NetMHCIIpan-4.3 binding annotations are prepared in the
[private HLA workflow](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition/hla).
Support is DR-only because source typing lacks DQA1. Select the curated
aggregate with `HLA_NMII_CORES`. AlphaNovo inference reads the configured,
pre-staged HDF inputs directly.

`hla/eval` scores the registered full/heldout matrix; resource overrides are
listed in the [parent guide](../README.md#scheduled-commands).

MetaPTCM training includes synthetic HLA-type ligands. Motif agreement describes
binding-predictor plausibility; independent sequencing validation requires other
evidence.
