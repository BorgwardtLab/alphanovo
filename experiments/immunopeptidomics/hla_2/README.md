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

NetMHCIIpan-4.3 requires its licensed installation (`NETMHCIIPAN_HOME`). Binding
support is DR-only because source typing lacks DQA1. Submit per-allele annotation
and merge with:

```bash
uv run python -m alphanovo.cli.submit hla/alleles-ii
uv run python -m alphanovo.cli.submit hla/merge-ii --dependency ALLELE_ARRAY_ID
```

The array reads `drb1_alleles_pxd6939.txt`; the merge requires the complete array
to succeed. `materialize_nmii_cores build` and `merge` support explicit directories
for individual alleles. Select the aggregate with `HLA_NMII_CORES`.

`build_hdfs.py` prepares mzML inputs; AlphaNovo inference runs here. Native
baseline preparation and execution live in the
[private HLA workflow](https://github.com/BorgwardtLab/alphanovo_baselines/tree/main/campaigns/acquisition/hla).
`hla/eval` scores the registered full/heldout matrix; resource overrides are
listed in the [parent guide](../README.md#scheduled-commands).

MetaPTCM training includes synthetic HLA-type ligands. Motif agreement describes
binding-predictor plausibility; independent sequencing validation requires other
evidence.
