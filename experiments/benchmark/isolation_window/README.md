# Isolation-window comparison data

Generate the source tables for the recorded-window versus 50-ppm composite from
completed native predictions and their original input metadata. These commands
export data only. The composite renderer remains at
[`outputs/isolation_window_paper_overview/render_composite.py`](../../../outputs/isolation_window_paper_overview/render_composite.py).

From the repository root, with the recorded inference manifest and source files
available at their declared paths. Before rendering new inputs, create the
coordinate audit described under [centred views](#centred-histogram-views):

```bash
uv run --no-sync python -m experiments.benchmark.isolation_window prepare \
  --manifest /absolute/completed/inference/manifest.json \
  --datasets /absolute/datasets.csv \
  --output-root outputs/isolation_window_rebuild/inputs

MPLBACKEND=Agg PYTHONPATH="$PWD" uv run --no-sync python \
  outputs/isolation_window_paper_overview/render_composite.py \
  --input-root outputs/isolation_window_rebuild/inputs \
  --coordinate-audit-path outputs/isolation_window_scan/histogram_coordinate_audit.json \
  --output-root /absolute/shared/figure-directory
```

`prepare` requires a fresh output directory and writes:

- `datasets.csv`: explicit species, dataset and reference-label search workflows.
- `analysis/`: paired spectrum scores and correctness, native precision–recall
  curves, operating-point counts, paired bootstrap differences, bootstrap draws
  and input/configuration/alphabet identities in `pairing_audit.json`.
- `paired_effects/`: correctness gains/losses and a receipt binding them to the
  completed analysis.
- `precursor_metadata/`: original per-spectrum precursor/window metadata and
  source identities. Source HDF/Arrow files are read-only.
- `reference_th/` and `reference_ppm/`: complete histogram bin counts,
  spectrum-denominated proportions, bin definitions and source identities.
- `preparation.json`: source and generated-table hashes.

The retained protocol uses native scores with their existing penalties, both
all-emitted and score-at-least-zero operating points, and 2,000 paired backbone
bootstrap resamples with seed 42. Backbones use original unmodified source labels
with I/L equivalence; rates retain all reference spectra as their recall and
coverage denominator. Histogram bins span the full range, with widths 0.01 Th
and 10 ppm; boundaries use the configured 50-ppm rule and recorded windows at
isotope error zero. No isotope folding, tail trimming or pseudocounts are added.

Run `analyze`, `precursors`, `histograms` or `transitions` with `--help` to rebuild
one data stage. The source adaptations identify their original commit beside
the implementation. No historical standalone-panel renderer is imported.

The completed figure and saved inputs remain under
`/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/isolation_window/paper_overview/`.
The current `typical_scan/` composite shows absolute recall and precision
percentages and correctly identified spectrum counts from
`analysis/operating_points.csv`, checked against the paired spectrum records.
Recall divides correct spectra by all reference spectra; precision divides
correct predictions by retained predictions. The rate panels show observed
estimates without confidence intervals: the saved intervals apply to paired
differences. The composite displays N. crassa, P. tricornutum, C. velia and
O. latipes, with M. domestica omitted from the result panels. Four Th histogram
panels form a 2×2 grid; each pairs an isolation overview with a ppm-boundary
zoom. All source tables retain the original five cohorts, and the ppm-unit
histogram data remain available from the data producers.
The saved `inputs/analysis/pairing_audit.json` records the original DAIS inference
manifest, checkpoint and prediction identities. Full native-output verification
requires that manifest, checkpoint, each inference destination's `config.yaml`
and `execution.json`, and its native prediction CSV. Those DAIS paths are not
available in this local figure bundle. The five original HDF metadata sources
are available under
`/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/curated/five_v083_deleaked_isowin/hdf/`.

The available paired spectra reproduce the saved operating points, transitions
and bootstrap intervals exactly. The original HDF metadata reproduce both saved
histogram CSVs byte-for-byte. These checks validate the data generators; they do
not repeat the native-prediction verification against unavailable DAIS files.

## Centred histogram views

The overview limits are symmetric about the recorded isolation-window midpoint
and enclose the union of each displayed cohort's 0.5th–99.5th percentile bins
and every occupied isolation-boundary bin. The current limits are ±1 Th. The
adjacent ±0.1 Th zoom includes every occupied ppm-boundary bin. Both views
retain the original 0.01 Th bins, logarithmic y limits and complete-cohort
denominators. Cropped left/right reference-spectrum counts are displayed;
cropping does not filter spectra or recompute performance.

`histogram_coordinate_audit.py` proves that the original model-input coordinate
equals the recorded window midpoint within 1e-9 Th. Its producer verifies the
original HDF scalar metadata against `selection.json` and binds the exact
histogram CSV. It recomputes every Th bin for reference offsets and both window
edges from the source spectra, including their complete denominators. A ppm
histogram or a different bin population cannot certify the coordinate labels.
Regenerate older receipts that lack this source-bin proof. The portable receipt
lets the renderer verify this relabelling
without accessing the HDFs. Generate it at a fresh destination when preparing
new inputs, then pass that path with `--coordinate-audit-path`:

```python
from pathlib import Path
from experiments.benchmark.isolation_window.histogram_coordinate_audit import export_coordinate_audit

export_coordinate_audit(
    Path("outputs/isolation_window_scan/selection.json"),
    Path("outputs/isolation_window_rebuild/inputs/reference_th/reference_histogram_bins.csv"),
    ["N_crassa", "Phaeodactylum_tricornutum", "Chromera_Velia", "Oryzias_latipes"],
    Path("outputs/isolation_window_scan/histogram_coordinate_audit.json"),
)
```

## One measured scan in the composite

The scan strip retains a real spectrum nearest the original five-cohort pooled median model-input m/z
and median recorded isolation width. Selection minimizes the sum of absolute
fractional deviations from those two medians, with deterministic dataset/index
tie-breaking. It retains every source spectrum appearance and does not use
reference labels, correctness or prediction scores for selection:

```bash
uv run --no-sync python -m experiments.benchmark.isolation_window scan-geometry \
  --hdf-dir /absolute/original/isolation-window/hdf \
  --datasets /absolute/datasets.csv \
  --output outputs/isolation_window_scan/selection.json
```

Run `scan_raw.py` in the existing AlphaRaw Pixi environment to recover the chosen
scan's direct monoisotopic trailer value and measured MS1 profile. Submit the
CPU extraction with `sbatch`, using the source acquisition and native scan from
the selection receipt:

```bash
pixi run --frozen --no-install --manifest-path "$ALPHARAW_MANIFEST" \
  python -m experiments.benchmark.isolation_window.scan_raw \
  --source "$RAW_FILE" --native-scan "$NATIVE_SCAN" \
  --output outputs/isolation_window_scan/raw
```

The exported survey is the instrument-associated `Master Scan Number`, verified
to be an earlier MS1 scan. It is not replaced by the closest preceding survey.
The displayed scan identifiers are native Thermo RAW scan numbers, starting at
one and spanning all MS levels in that acquisition. They are labelled `MS1
scan #…` and `MS2 scan #…`. The historical HDF `source_spec_idx` remains the
zero-based acquisition index; the native MS2 scan number is that index plus one.
This follows the vendor's
[scan-number definition](https://documents.thermofisher.com/TFS-Assets/CMD/manuals/Man-XCALI-97542-MSFileReader-30-Ref-ManXCALI97542-A-EN.pdf#page=54),
with numbering-base and scope recorded in the composite manifest.
The worker saves native profile points and direct trailer values without
centroiding, synthetic peaks or a missing-monoisotope fallback. The receipt binds
source bytes, acquisition scans, extraction code and exported spectrum hashes.

The composite's `--scan-root` directory contains `selection.json`,
`scan_metadata.json` and `ms1_spectrum.csv`. It draws the measured MS1 profile,
the recorded isolation interval and the actual 50-ppm interval at their true m/z
scale. The ppm interval remains centred on the historical model input used by
the experiment; that input equals the isolation target here. The independently
measured MS1 precursor is marked separately. The full-window overview has bold
blue isolation edges and dark dashed ppm edges, with grey background and muted
signal outside the isolation interval. A linked ±150-ppm zoom resolves the ppm
boundaries and measured precursor profile. Both views use identical y limits and
one intensity divisor: the largest measured intensity within the overview's
m/z range. These are display limits; the saved measurements remain complete.

In the complete original cohort, O. latipes spectrum 291902 matches both pooled
medians exactly. Its MS2 scan is 1434 and its associated MS1 scan is 1420. The
revised composite and these small scan receipts are in the shared figure
directory's `typical_scan/` subdirectory. No standalone scan-panel export is added.
