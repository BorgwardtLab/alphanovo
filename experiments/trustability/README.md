# Figure 3

Run from the repository root after the Figure 6 table stage:

```bash
uv sync --extra figures --extra dev
uv run python -m experiments.trustability.tables
uv run python -m experiments.trustability.trustability_figure
```

Both stages accept `--config` and default to
`experiments/dark_immunopeptidome/figures.yaml`, shared with Figure 6. It defines required
recorded inputs, output directories and scientific settings. Paths resolve relative to
that configuration file; interpolation shares the Figure 6 detection matrix and
acceptance thresholds. The `recorded_dia` directory holds the existing selected-precursor,
measured-fragment and predicted-fragment tables.
Changing an output directory does not change those recorded inputs.
`experiments/dark_immunopeptidome/figure_layouts.yaml` defines the 180 × 170 mm canvas,
panel positions, letters, fragment-label offsets and legends. Both stages log to standard
output and their output directories. The renderer writes an editable PDF and a 300 dpi
PNG at fixed dimensions.

## Recorded evidence and population

The table stage makes no new predictions, raw extractions or searches. It checks every
selected precursor against the recorded best-PEP run, exact library spelling and charge.
Missing evidence stops the stage with a CSV listing every missing selection; an absent
library RT also stops the stage. Fragment agreement requires the configured minimum
number of shared ions, with exclusions written separately. Population counts are saved
with the four scientific tables.

The Figure 6 matrix defines canonical and additional populations after I/L normalization.
Source matches and peptides outside that matrix are excluded. Acceptance uses a strict
PEP bound and minimum stripped length, with no additional q-value cutoff.

- Panel g counts unique backbone bonds supported by observed b/y fragments in the selected
  best-PEP run; complementary ions count as one bond. Each distribution is normalized to
  its own precursor count.
- Panel h compares median observed RT across accepted runs with the original library RT
  for the best-PEP spelling and charge, before DIA-NN run calibration.
- Panel i correlates measured and recorded predicted intensities, joining exact sequence,
  precursor charge, ion series, fragment number and fragment charge. The displayed density
  is reflected about r = 1.
- Panel j groups I/L-equivalent modified sequences and charges within each cell-line/IFNγ
  condition. Keep the lowest-PEP row within each distinct run, then require positive
  quantities in at least three runs. CV is sample standard deviation divided by mean.
  The violin contains quartile boxes and 5th/95th percentile whiskers.

Panels b–e retain the existing foreign and shuffled entrapment calibration tables.
`alphanovo/utils/figures/calibration.py` supplies the shared estimator drawing used here
and by the DDA supplement. Panel f retains the AESPIKPSW 2+ DIA extraction in
`20251126_OA3_Eno03_16p3min_MW_DIA_HumanP1_2_C7`: mirror intensities, mass errors and
chromatograms come from the same recorded extraction. Shared spectrum drawing lives in
`alphanovo/utils/figures/spectra.py`; colours and typography use the shared figure settings.
The panel arrangement is retained.

`dia_evidence.py` remains the separate raw-extraction utility for previously prepared
inputs, using `raw_requirements.txt` and the alphadia-validate slicer. It is not invoked
by these two regeneration stages. Review outputs and scientific differences remain
outside Git in the configured shared output directory.
