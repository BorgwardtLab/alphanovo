# Training proximity and peptide performance

The paper compares AlphaNovo and InstaNovo+ peptide recall and precision across
HLA-I, HLA-II and non-tryptic PSMs grouped by similarity to AlphaNovo training
peptides. Both models use the same reference PSMs.

The shared suite produces the paper figure with
[`reproducibility/training_proximity/paper-gate.sh`](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/reproducibility/training_proximity/paper-gate.sh).
The producer imports the following functions from this repository.

- `distances.nearest_training` finds the minimum edit distance and a training
  backbone at that distance.
- `report._subset_masks` selects overlapping training-relative subsets and
  their complements. `report._distance_groups` groups PSMs by edit distance.
- `report.confidence_intervals` uses `ptm_holdout_bootstrap._bootstrap_groups`
  for paired backbone resampling. `report._attach_intervals` joins the intervals
  to the observed recall and precision.
- `report.draw_distances` draws the distance panels, and
  `report.save_figure_formats` writes the PDF and PNG.
