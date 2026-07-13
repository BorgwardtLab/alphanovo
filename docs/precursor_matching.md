# Precursor matching

AlphaNovo compares each predicted peptide mass with the observed precursor during
constrained decoding and when applying beam confidence penalties. The
`inference.precursor_match_mode` setting selects the bounds used for that comparison.

## Choosing a mode

| Mode | Matching bounds | Requirements | Expected trade-off |
| --- | --- | --- | --- |
| `window` | The per-spectrum isolation window from the mzML file | A complete isolation window for every spectrum | Higher recall, lower precision |
| `ppm` | `inference.precursor_mass_tol` around the reported precursor m/z | No isolation-window metadata | Higher precision, lower recall |

Use `window` to maximize recall and discovery when complete isolation-window
metadata is available. Use `ppm` when per-call precision matters more or the input
does not contain isolation windows.

For example, a commonly used isolation window of about ±0.7 Th is considerably
wider than a tolerance of ±50 ppm, which is approximately ±0.035 Th at m/z 700.
A predicted beam whose mass falls outside the selected bounds receives a confidence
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

## Why `ppm` loses recall

`ppm` mode constrains decoding to the instrument-reported precursor m/z. That value
can contain a wrong-monoisotope selection of about 1 Da divided by the charge
(approximately 0.5 Th at charge 2) or pre-calibration drift. When the reported m/z
is inaccurate, the true peptide can fall outside the tight ppm bound and be
rejected. A wider isolation window can still contain it, allowing `window` mode to
reach peptides that `ppm` mode cannot.

`isotope_error_range` recovers some +1 monoisotope-selection errors, but it does not
recover sub-Dalton drift. The recall difference is therefore a property of the
decoding constraint rather than of a particular reference dataset. It would be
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
