# Isolation-window inputs

Use recorded acquisition windows and the same spectra, labels and checkpoint for
the ppm and window inference modes. Input preparation reads the selected HDFs
and writes metadata tables under a supplied output directory.

For the labelled species cohort, `acquisition_metadata` provides `prepare`,
`acquisitions` and `finalize` commands. Prepare the selected window cell, staged
acquisition directory and output directory:

```bash
uv run python -m experiments.ablations.isolation_window.acquisition_metadata prepare \
  /path/to/window_cell /path/to/staged_raw /path/to/acquisition_metadata
```

The window cell contains `hdf/<species>.hdf`; the staged directory contains
`copy_plan.json` and the acquisition files. Preparation checks precursor values
and label masses. The acquisition pass reads the recorded Thermo precursor
centre, width and retention time; finalization joins these measurements to the
labels and writes `offsets.csv`.

Join curated HDF spectra through project, raw name and `source_spec_idx`, rather
than a reindexed `spec_idx`. This cohort uses zero-based `source_spec_idx`, so the
Thermo scan number is that value plus one. Check retention time and precursor
metadata to establish the scan mapping. Multiple peptide labels for one
acquisition remain separate spectrum-label entries in their original order.

Run acquisition extraction through CPU SLURM allocations. Use the rawiso Pixi
environment for Thermo/.NET access and `uv run` for the Python preparation
commands.
