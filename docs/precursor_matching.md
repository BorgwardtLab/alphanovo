# Precursor matching

AlphaNovo compares each predicted peptide mass with the observed precursor when
applying confidence penalties and computing precursor-match metrics. With
`model.use_constraints=true`, beam search is also constrained to peptides that fit
the precursor. The `inference.precursor_match_mode` setting selects the bounds used
for that comparison.

## Defaults

`alphanovo-inference` uses `inference.precursor_match_mode=auto`, which selects `window` when every
spectrum with a precursor charge has an isolation window and `ppm` when none has. When only some have
one, it stops before the model loads, because one mode applies to the whole run. Streamed Arrow data uses
`window`, and so do the search workflows and `scripts/evaluate_per_file.py` unless their settings select
a mode. Inference sets
`model.use_constraints=false`: beam search runs without AlphaNovo's logits
processors, and a candidate outside the selected bounds stays in the output with a
confidence penalty of 1.0. `config/inference.yaml` sets 10 beams per decode direction
and returns the 20 highest-scoring candidates per spectrum. `model.use_constraints=true` adds the padding-token,
minimum-length, terminal-modification and precursor-mass logits processors to beam
search.

Training keeps `inference.precursor_match_mode=ppm` and `model.use_constraints=true`
through `config/train.yaml`. Validation during training decodes greedily, and `window`
mode would require isolation windows in the validation data.

## Choosing a mode

| Mode | Matching bounds | Requirements | Expected trade-off |
| --- | --- | --- | --- |
| `window` | The per-spectrum isolation window stored in the HDF | A per-spectrum window at inference (enforced there, not at conversion; see below) | Higher recall, lower precision |
| `ppm` | `inference.precursor_mass_tol` around the reported precursor m/z | No isolation-window metadata | Higher precision, lower recall |

Use `window` to maximize recall and discovery when complete isolation-window
metadata is available. Use `ppm` when per-call precision matters more or the input
does not contain isolation windows.

For example, a commonly used isolation window of about ±0.7 Th is considerably
wider than a tolerance of ±50 ppm, which is approximately ±0.035 Th at m/z 700.
A prediction whose mass falls outside the selected bounds receives a confidence
penalty of 1.0.

Configure the mode in the inference config:

```yaml
inference:
  precursor_match_mode: window
  precursor_mass_tol: 50
  isotope_error_range: [0, 1]
```

`precursor_mass_tol` is used only in `ppm` mode. `isotope_error_range` specifies
the isotope errors considered with either type of matching bound.

## Missing or invalid isolation windows

The isolation window is only required at inference in `window` mode. `auto` checks the
windows of HDF input before the model loads; after that they are enforced at a single point: the scoring chokepoint (collate, decoding, metrics, and
external evaluation, all via `validate_isolation_window_tensor`).

Everything upstream is deliberately lenient and never aborts on a window problem:

- The mzML and MGF converters record `NaN` for all three isolation-window columns
  when a spectrum has no usable window, has incomplete or nonnumeric metadata, or
  carries a non-finite or negative-offset value. The spectrum is still written; mzML
  logs per-spectrum warnings, while MGF emits the per-file summary described below.
- The HDF/Arrow preprocessing steps (`convert_hdf_arrow`, `preprocess_training_data`,
  `merge_speclibs`, `filter_validation_hdf`, `reshard`, `cap_psm_per_group`,
  `split_materialized_hf_dataset`) coerce the columns to `float64`, warn about missing
  or invalid rows, and pass them through unchanged. A partial column schema (some but
  not all three columns) is warned about and treated as absent.

The problem surfaces only when the data is actually used:

- In `ppm` mode the isolation-window columns are ignored, so data with missing or
  invalid windows converts and runs without error.
- In `window` mode a `NaN` row raises `IsolationWindowMissing` and an infinite or
  negative-offset row raises `IsolationWindowInvalid` at collate time; a source whose
  window columns are entirely absent (or only partially present) raises
  `IsolationWindowMissing` when the dataset is loaded. Use `ppm` mode, or regenerate
  the source with complete windows, to resolve it.

### MGF metadata

The MGF converter always writes the three canonical HDF isolation-window columns. It
recognizes either:

- `ISOLATION_WINDOW_TARGET_MZ`, `ISOLATION_WINDOW_LOWER_OFFSET`, and
  `ISOLATION_WINDOW_UPPER_OFFSET`; or
- `ISOLATION_WINDOW_TARGET_MZ` and `ISOLATION_WIDTH`.

`ISOLATION_WIDTH` is the total width, so the converter writes half of it as each
offset. The target must be explicit: `PEPMASS` is not substituted for a missing
`ISOLATION_WINDOW_TARGET_MZ`. A complete explicit offset pair takes precedence over
`ISOLATION_WIDTH`; a partial pair is treated as incomplete rather than falling back
to width.

Missing, partial, nonnumeric, nonfinite, or negative-offset MGF metadata becomes
`NaN` in all three HDF columns. Conversion continues and emits at most one summary
warning per file. With `auto`, AlphaNovo inference matches a file without any window in `ppm` mode
and stops when only some spectra lack one; select `inference.precursor_match_mode=ppm` to use
such a file. This restriction does not define how other HDF consumers may process the file.

## Why `ppm` loses recall

`ppm` mode accepts only peptides close to the instrument-reported precursor m/z:
constrained beam search cannot generate any other peptide, and unconstrained beam
search penalizes it. The reported m/z can contain a wrong-monoisotope selection of
about 1 Da divided by the charge (approximately 0.5 Th at charge 2) or
pre-calibration drift. When it is inaccurate, the true peptide can fall outside the
tight ppm bound and be rejected. A wider isolation window can still contain it,
allowing `window` mode to reach peptides that `ppm` mode cannot.

`isotope_error_range` recovers some +1 monoisotope-selection errors, but it does not
recover sub-Dalton drift. The recall difference is therefore a property of the
matching bounds rather than of a particular reference dataset. It would be
expected to shrink against a reference that itself trusted the reported precursor
m/z.

## Evaluation evidence

The recall and precision trade-off was observed in two independent evaluations:

- On the nine-species/MetaPTCM de novo benchmark, using peptide ground truth from
  database search, `window` achieved mean `mass_pep_recall` of 0.435 compared with
  0.422 for `ppm`. Mean `mass_pep_precision` was 0.453 compared with 0.474, while
  peptide accuracy was essentially tied at approximately 0.307.
- On the HumanP1 HLA immunopeptidomics evaluation, using orthogonal DIA-NN
  confirmation, `window` retained more high-confidence novel peptides and produced
  more DIA-confirmed peptides in absolute terms, with a slightly lower confirmation
  rate per candidate.

Database-search ground truth is an accepted peptide-sequence assignment, not an
independent measurement of the true precursor m/z. Search parameters can therefore
bias which spectra receive labels. A tight search around the reported precursor can
exclude spectra with precursor errors, removing cases where `window` helps and
favouring `ppm`. Recalibration, isotope correction, or recalculated precursor masses
can retain more of those spectra and expose a larger `window` advantage.

[MaxQuant detects MS1 isotope patterns and recalibrates masses before applying
tighter tolerances in subsequent searches](https://pmc.ncbi.nlm.nih.gov/articles/PMC7261821/).
MSFragger provides analogous controls through
[`calibrate_mass`, `isotope_error`, and
`precursor_mass_mode`](https://github.com/Nesvilab/MSFragger/wiki/Setting-the-Parameters),
but these settings are not guaranteed to be equivalent. Mixed-engine ground truth
does not invalidate a within-spectrum comparison because both modes use the same
peptide label, but it can bias the aggregate effect size. The strongest check is to
report the `window` versus `ppm` difference separately by search-engine provenance.
