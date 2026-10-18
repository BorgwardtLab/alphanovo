# PXD006939 reference and held-out benchmark

PXD006939 remains the dual-class immunopeptidomics benchmark. HLA-I and HLA-II are evaluated
separately against the Chong-2018 search reproduction. The current workflow retains sequencing
metrics, reference-backbone recovery and paired motif panels; it does not include augmented FASTA
searches, extra predictor-comparison studies or standalone allele atlases.

## Source and search reference

- Accession: [PXD006939](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD006939).
- Publication: Chong & Bassani-Sternberg 2018, *Molecular & Cellular Proteomics*.
- Instrument: Thermo Q-Exactive HF; sequential HLA-I and HLA-II immunoaffinity fractions.
- Read-only reproduction: `/fs/pool/pool-mann-projects/Lebedev/immunopeptidomics/benchmarking`.
- Reference typing and run/class assignments: the reproduction's `samples.csv`.

| Reference | HLA-I | HLA-II |
|---|---:|---:|
| Runs in the complete reproduction | 54 | 43 |
| Accepted PSMs | 957,626 | 478,032 |
| Reference peptide lengths | 8–25 aa | 8–25 aa |

These describe the complete source, not the smaller declared publication cohort.

The reproduction uses MSFragger 4.3, MSBooster and Percolator through FragPipe 23.1, with an
unspecific digest, 6 ppm precursor and 20 ppm fragment tolerances, and 1% peptide/ion/PSM FDR.
There are no fixed modifications. Variable modifications include methionine oxidation,
protein N-terminal acetylation and cysteine carbamidomethylation. The source's own configuration
and README remain authoritative; no binding predictor constrains the reference search space.

The reference builder consumes those results; it neither reruns the search nor changes its FDR.
It preserves `sequence`, `mods` and `mod_sites`, validates chemistry, and adds genotype metadata,
reference length and `scan = spec_idx + 1`. That spectrum offset connects the reproduction's
zero-based MS2 indices to the prediction keys.

```bash
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt verify-offset \
  --previous "$PREVIOUS_GT" --hla-class I
```

## Existing holdout

The published source holdout is
`/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/PXD006939_deleaked`.
It was constructed for MetaPTCM `v0.8.3_holdout10`, rather than selected from current model predictions:

1. Roughly 10% of I/L-collapsed peptide sequences were deterministically withheld during corpus construction.
2. Spectra present in training under a conflicting peptide assignment were removed as well.

The full source holdout contains 94,523 HLA-I and 47,261 HLA-II PSMs. Its construction record lives
beside the shared dataset. This corpus-level exclusion does not by itself certify any particular
checkpoint's initialization, training or selection independence.

```bash
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build-deleaked
uv run python -m experiments.immunopeptidomics.shared.deleak materialize
```

`materialize` validates the existing derived holdout parquets; it does not overwrite them or choose
another split.

## Evaluation population and input coverage

A campaign freezes its declared run list before inference. Every reference-labelled spectrum in
those runs must be supplied to every compared model. Evaluation then selects the existing holdout
within that fixed run cohort. Missing predictions remain recall misses; the population must never
be narrowed to the intersection of successful predictions.

The repaired publication cohort has 64,123 held-out HLA-I and 42,861 held-out HLA-II spectra. The
HLA-I length panels use reference lengths 8–11 aa, containing 60,407 spectra. Those are campaign
populations, not totals for every available PXD006939 run.

Historical MGFs had been selected using a superseded reference. Reusing them after the reference
changed left labelled spectra without any inference input opportunity. Complete-input staging now
checks the exact spectrum keys and rejects that mismatch instead of treating it as model abstention.

## Retained metrics and motif producers

Native model outputs are decoded using their saved vocabulary and converted to canonical sequence,
modification and site annotations. The shared PTM-aware Novor matcher compares each prediction to
its own reference spectrum. Correctness is mass equivalence within configured tolerances, not exact
chemical identity or experimental PTM localization.

Reference-backbone recall deduplicates the reference sequences but requires a same-spectrum
PTM-aware match for recovery. Invalid emissions remain precision errors; absent predictions remain
recall misses. Confidence curves and length summaries retain their explicit denominators.

The HLA-I motif producer uses NetMHCpan reference binder membership and paired nine-residue
predictions. The HLA-II producer uses NetMHCIIpan core registers. Both report retained populations
and exclusions. These predictor-conditioned motifs establish computational plausibility, not
independent sequencing correctness.

Active producers:

- `experiments/immunopeptidomics/hla_1/make_pxd6939_hla1_length_recall.py`
- `experiments/immunopeptidomics/hla_1/make_pxd6939_hla1_motif_mirror.py`
- `experiments/immunopeptidomics/hla_2/make_pxd6939_length_recall.py`
- `experiments/immunopeptidomics/hla_2/make_pxd6939_hla2_motif_mirror.py`
- `experiments/benchmark/compositing/render_benchmark.py` for the publication composite.

See the [shared workflow instructions](../experiments/immunopeptidomics/shared/README.md) for
campaign configuration, saved alphabet requirements and complete-input staging.
