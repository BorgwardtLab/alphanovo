# Training proximity and peptide performance

The paper compares AlphaNovo and InstaNovo+ peptide recall and precision across
HLA-I, HLA-II and non-tryptic PSMs grouped by similarity to AlphaNovo training
peptides. Both models use the same reference PSMs.

The suite's paper producer assembles the cohorts, measures distances to the
nearest training backbone and reports results by distance and training-relative
subset. Its entry point is
[`paper-gate.sh`](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/reproducibility/training_proximity/paper-gate.sh).

For the checkpoint comparison, import
`experiments.benchmark.bootstrap_metrics.bootstrap_peptide_groups` to resample
reference backbones across models. `report.confidence_intervals` uses the same
function across overlapping subsets and distance bins within each cohort.
Pass the figure from `report.draw_distances` and its PDF path to
`alphanovo.utils.figures.layout.save_artwork` to write the PDF and PNG.
