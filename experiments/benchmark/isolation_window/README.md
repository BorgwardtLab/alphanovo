# Isolation-window comparison data

Generate recorded-window versus 50-ppm comparison tables from configured source
metadata and saved predictions. Paths are trusted: the commands do not require
source hashes, execution receipts, coordinate audits, or access to checkpoints.
They check spectrum pairing, reference labels, precursor geometry and complete
histogram populations directly.

## Configure paths

Supply a JSON configuration with one source declaration and both precursor modes
for each dataset. Relative paths resolve from the configuration file's directory,
independently of the command's working directory:

```json
{
  "checkpoint": "weights/model.ckpt",
  "datasets": [
    {
      "name": "N_crassa",
      "regime": "phospho",
      "path": "sources/N_crassa.hdf",
      "files": ["sources/N_crassa.hdf"]
    }
  ],
  "jobs": [
    {
      "dataset": "N_crassa",
      "mode": "ppm",
      "config": "inference/ppm/config.yaml",
      "predictions": "inference/ppm/results/N_crassa_predictions.csv"
    },
    {
      "dataset": "N_crassa",
      "mode": "window",
      "config": "inference/window/config.yaml",
      "predictions": "inference/window/results/N_crassa_predictions.csv"
    }
  ]
}
```

The selected inference YAML files must use the declared checkpoint and source
dataset and agree on scientific settings apart from `precursor_match_mode`.
Checkpoint paths describe the paired measurement; scoring reads saved
predictions without reopening model weights. Reference labels are read from the
declared HDF or Arrow files, and each prediction must match its source spectrum
and encoded reference. Missing or duplicate spectra fail.

The `precursors` command needs only the `datasets` section. Dataset `files` retain
their declared order, and repeated acquisitions remain separate spectrum entries.

## Generate tables

For the complete five-cohort comparison, also supply a CSV with one `dataset`,
`species` and `search_workflow` declaration per cohort:

```bash
uv run --no-sync python -m experiments.benchmark.isolation_window prepare \
  --config /path/to/comparison.json \
  --datasets /path/to/datasets.csv \
  --output-root outputs/isolation_window/inputs
```

The fresh output directory contains:

- `analysis/`: paired spectrum scores and correctness, precision–recall curves,
  operating-point counts, paired backbone bootstrap differences and draws.
  `analysis.json` describes input paths, settings and spectrum counts.
- `paired_effects/`: correctness gains and losses checked against the paired
  spectrum records and their recall differences.
- `precursor_metadata/`: unchanged precursor and recorded-window metadata.
- `reference_th/` and `reference_ppm/`: complete bin counts, per-dataset spectrum
  denominators and coordinate definitions.
- `datasets.csv` and `preparation.json`: dataset declarations and table paths.

Run `analyze`, `precursors`, `histograms`, `transitions` or `scan-geometry` with
`--help` for individual stages. Outputs stay outside the read-only source
directories. Source adaptations cite their original implementations in code.

Native scores retain their existing penalties. Both all-emitted and
score-at-least-zero operating points use all reference spectra for recall and
coverage. Paired bootstrap draws use original unmodified I/L-normalized peptide
backbones and retain spectrum weighting; undefined and degenerate intervals
remain explicit.

## Histogram coordinates

Histograms use `precursor_mz - precursor_mz_observed`, with recorded isolation
edges expressed relative to the same model input. Ppm offsets normalize by each
spectrum's input m/z. Full-range common bins retain repeated acquisitions, empty
bins and every spectrum in each dataset. There is no isotope folding, tail
trimming, pseudocount or population filter.

`reference_histogram_definitions.json` records the coordinate and each dataset's
largest absolute difference between the model input and the recorded window
midpoint, computed directly from the supplied metadata. An asymmetric window's
midpoint is `target_mz + (upper_offset - lower_offset) / 2`; agreement with the
target alone does not establish agreement with the midpoint. A plot must use the
recorded coordinate rather than relabel an unmatched input as a midpoint.

## One measured acquisition scan

Select a real spectrum nearest the complete cohort's median model-input m/z and
median recorded isolation width:

```bash
uv run --no-sync python -m experiments.benchmark.isolation_window scan-geometry \
  --hdf-dir /path/to/source/hdf \
  --datasets /path/to/datasets.csv \
  --output outputs/isolation_window/scan/selection.json
```

The dataset CSV also declares `acquisition_project`. Selection uses every source
spectrum appearance, with deterministic dataset/index tie-breaking; reference
labels, correctness and prediction scores do not influence it.

Extract the selected acquisition's direct monoisotopic trailer and measured MS1
profile using the existing AlphaRaw Pixi environment in a CPU Slurm job:

```bash
pixi run --frozen --no-install --manifest-path "$ALPHARAW_MANIFEST" \
  python -m experiments.benchmark.isolation_window.scan_raw \
  --source "$RAW_FILE" --native-scan "$NATIVE_SCAN" \
  --output outputs/isolation_window/scan/raw
```

The measured survey is the earlier MS1 identified by the instrument's `Master
Scan Number` trailer. Native Thermo scan numbers start at one; the source
`source_spec_idx` is zero-based. The scan loader checks the scan number,
retention time, isolation geometry and measured point counts; acquisition names
and projects remain descriptive metadata rather than restrictions on file paths.
It reads `selection.json`, `scan_metadata.json` and `ms1_spectrum.csv` directly;
no source or output fingerprint is required. Profile points are retained without
centroiding, synthetic peaks or a missing-monoisotope substitute.
