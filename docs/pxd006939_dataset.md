# PXD006939 reference and holdout

The benchmark evaluates HLA-I and HLA-II against the Chong & Bassani-Sternberg
2018 search reproduction of [PXD006939](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD006939).
The data comprise sequential HLA-I/HLA-II immunoaffinity fractions acquired on a
Thermo Q-Exactive HF.

## Sources and search settings

- Read-only reproduction: `/fs/pool/pool-mann-projects/Lebedev/immunopeptidomics/benchmarking`.
- Typing and run/class assignments: the reproduction's `samples.csv`.
- Construction-time holdout: `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/PXD006939_deleaked`.

The reference search uses MSFragger 4.3, MSBooster and Percolator through FragPipe
23.1: unspecific digest, 8–25 aa, 6 ppm precursor/20 ppm fragment tolerances and
1% peptide/ion/PSM FDR. There are no fixed modifications. Variable modifications
include methionine oxidation, protein N-terminal acetylation and cysteine
carbamidomethylation; the source configuration defines the complete set.

The builder preserves accepted PSMs and validates `sequence`, `mods` and
`mod_sites`. It adds genotypes, peptide lengths and `scan = spec_idx + 1`, mapping
zero-based MS2 indices to prediction keys. It applies no additional FDR or length
filter.

```bash
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build-deleaked
uv run python -m experiments.immunopeptidomics.shared.deleak materialize
```

`materialize` validates existing holdout parquets without rewriting them.

## Holdout and evaluation population

The MetaPTCM `v0.8.3_holdout10` holdout deterministically withheld about 10% of
I/L-collapsed peptides during corpus construction. Spectra assigned another
peptide in training were also removed. Construction is recorded beside the
source dataset. Establishing checkpoint independence additionally requires linked
initialization, training and selection records.

Declare runs before inference and supply every reference-labelled spectrum to
each model. Evaluation selects held-out references within those runs; missing
predictions remain recall misses. HLA-I length panels use reference lengths
8–11 aa. Exact input keys and cohort alignment are checked before scoring.

See the [HLA workflow](../experiments/immunopeptidomics/README.md) for configuration
and commands, the [evaluation methods](benchmark_methodology.md) for metrics and
motifs, and the [benchmark guide](../experiments/benchmark/README.md#latest-results)
for current result paths.
