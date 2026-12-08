# Isolation-window comparison

Compare recorded isolation windows with a 50-ppm precursor rule to measure their
effect on peptide recovery in the labelled five-species cohort.
Select the same checkpoint and spectra for both modes, retain prediction scores
and apply the precursor-mismatch penalty.

Plan the `metadata` study with the [inference workflow](../inference/README.md),
execute its saved configurations and pass the resulting analysis index as
`--manifest`. Use the same GPU for both modes of each dataset.
The analysis reads predictions from each saved configuration's `inference.output_path`.
Saved configurations supply the checkpoint and settings recorded for each mode.
Pair `metadata_ppm` with the default `holdouts` window evaluation; the analysis
restores the checkpoint vocabulary before interpreting prediction tokens.
[Input preparation](inputs.md) covers recorded window bounds and scan alignment.

For labelled spectra, `analyze_predictions` reports precision, recall and coverage
at two operating points: all emissions and score ≥0.
Precision is correct peptide predictions per retained prediction; recall is
correct peptide predictions per input spectrum; coverage is retained predictions
per input spectrum. Paired backbone bootstrap intervals describe sampling
uncertainty for the selected checkpoint.

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.analyze_predictions \
  --manifest /absolute/inference/full/manifest.json \
  --output /path/to/alphanovo_paper/supplementary_data/isolation_window/analysis
```

The analysis pairs spectra and recomputes peptide mass correctness.
`operating_points.csv` supplies recall, precision and correct-spectrum counts;
`paired_spectra.csv` retains the paired spectrum-level results. `differences.csv`
and `paired_replicates.npz` supply the manuscript's paired bootstrap intervals.
`analysis.json` records settings and cohort sizes.

The paper's current composite combines an illustrative MS1 scan, absolute recall
and precision, correct-spectrum counts and reference-precursor histograms. Its
assembly script lives outside this checkout; the paper's supplementary LaTeX
records that source. The commands here generate its scientific source data and
reference histogram panels.

Inspect reference-peptide offsets against the two precursor rules. Export the
input precursor metadata, then render a histogram per dataset. The paper's
`datasets.csv` supplies species names and reference-label search workflows:

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.precursor_inputs \
  --manifest /absolute/inference/full/manifest.json \
  --output /path/to/alphanovo_paper/supplementary_data/isolation_window/precursors.csv

uv run --no-sync python -m experiments.ablations.isolation_window.figures reference-histograms \
  --offsets /path/to/alphanovo_paper/supplementary_data/isolation_window/precursors.csv \
  --datasets /path/to/alphanovo_paper/supplementary_data/isolation_window/datasets.csv \
  --precursor-mass-tol 50 --unit th --bin-width 0.01 --y-scale log \
  --output-root /path/to/alphanovo_paper/figures/fig_supp/isolation_window/reference_th
```

Offsets are reference-peptide theoretical m/z minus model-input m/z. Window edges
and ppm boundaries use that coordinate and their per-spectrum values. Histograms
retain the full range, normalize by each cohort's spectrum count and export bin
counts including zeros. Boundaries show isotope error zero; inference applies
the configured isotope-error range to both modes. For ppm, use
`--unit ppm --bin-width 10` with a separate output directory.

The histogram command exports PDF and PNG panels, a standalone legend, bin
counts and plotting definitions.
