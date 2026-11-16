# Metaproteomics: adding AlphaNovo peptides to a reference search

This analysis asks whether AlphaNovo predictions recover peptides missing from a clustered gut
protein catalogue (UHGP-90). It compares a search of the reference alone (AN−) with a search that
also contains AlphaNovo candidates (AN+), tests whether candidates recur in held-out injections,
and maps the additional peptides to taxa and catalogue clusters. It produces Figure 5 and its
supplementary figure.

[metaproteome_workflow.py](metaproteome_workflow.py) is the entry point and [metaproteome.yaml](metaproteome.yaml) its
configuration. [metaproteome_cohort.csv](metaproteome_cohort.csv) lists the 48 acquisitions with their
prediction CSVs and mzML files. Searches run stock FragPipe through the
[shared DDA workflow](../../docs/dda_search_workflow.md) with the settings in
`config/dda_search.yaml`. [AGENTS.md](AGENTS.md) records the counting rules.

From the repository root, submit the stages. Each `submit` prints the
SLURM job ID; `--after` starts a stage only once the named jobs succeed, and
`--array-parallelism` limits how many candidate or search array tasks run at once. Each stage
requests the CPUs, memory and time listed for it under `resources.stages` in the configuration.
The configuration records the run behind the manuscript figure, so a new run needs a new
`output_root`.

```bash
config=experiments/metaproteomics_explorations/metaproteome.yaml
metaproteome() { uv run python -m experiments.metaproteomics_explorations.metaproteome_workflow "$@" --config "$config"; }
reference=$(metaproteome submit --stage reference-prepare)
inputs=$(metaproteome submit --stage inputs --after "$reference")
candidates=$(metaproteome submit --stage candidates --array-parallelism 2 --after "$inputs")
prepare=$(metaproteome submit --stage prepare --after "$candidates")
search=$(metaproteome submit --stage search --array-parallelism 4 --after "$prepare")
report=$(metaproteome submit --stage report --after "$search")
taxonomy=$(metaproteome submit --stage taxonomy --after "$report")
validation=$(metaproteome submit --stage validation --after "$report")
metaproteome submit --stage render --after "$taxonomy" --after "$validation"
```

The reference-only searches come first because their accepted matches label the spectra on which
the prediction score cutoffs are calibrated. They do not depend on the predictions, so
`reference_searches` links those of an earlier run with the same references and acquisitions.
With `reference_searches: null`, submit
`metaproteome submit --stage reference-search --array-parallelism 4 --after "$reference"` and start
`inputs` after it. Then `inputs` keeps the predictions of each acquisition
at a 5% pseudo-FDR (`selection.fdr`) through the
[pseudo-FDR filter](../../docs/dda_search_workflow.md#pseudo-fdr-filtering). Candidates run one
array task per discovery set and each search stage one per search. Rendering requires the Arimo
font.

## Terms

- **PSM**: a peptide identified in one measured spectrum. A peptide can have several PSMs.
- **Candidate**: a distinct predicted peptide (I and L treated as equal) considered for appending.
- **Ambiguity bag**: a stretch of a prediction whose residues are known but not their order.
- **Unique peptide**: a distinct peptide sequence after I/L normalization.
- **Cluster representative**: the protein UHGP-90 keeps for a cluster; the other proteins are its
  members.

## Pooled shuffled entrapment

The entrapment experiment pairs pooled candidates, including candidates with
unresolved residue order, with one shuffled control each. Controls preserve
composition, length and the C-terminal residue. They exclude reference matches,
all proposed sequences and mass-equivalent alternatives, and all proposed
ambiguity patterns at every score and beam.

Controls come from `alphanovo.entrapment.panels.build_shuffled_pairs`, the
routine of the cross-species entrapment panels: every pass draws one random
shuffle for each candidate still without a control and screens the new draws.
A candidate is dropped from the entrapment search after 20 rejected shuffles.
Its predictions remain in the control exclusion checks. The pairing receipt records the original candidate count and the
dropped candidates.

```bash
uv run python -m experiments.metaproteomics_explorations.entrapment submit \
  --config experiments/metaproteomics_explorations/entrapment.yaml
```

The configuration selects the saved Figure 5 run (`source_root`) and the output directory
(`paths.output_dir`), which must be new for a new run.
The shared search executor chains preparation, one search, analysis and rendering
on the configured partition. Use `submit --stage prepare` to generate and check inputs without
submitting a search. Each stage's resources use the shared `workflow.stages` format.
The saved FragPipe settings and pooled rescoring population are reused. Each
candidate sits next to its control in the FASTA, followed by their reversed
search decoys; entrapment controls are ordinary search targets.

Analysis refilters the scored search at the existing DDA FDR thresholds and reports
the shared lower, combined and paired estimates, before and after requiring PSM
probability ≥0.99. Counts use distinct complete I/L-equivalent candidate/control
sequences of 9–30 residues. The denominator excludes reference-shared assignments
and shorter digestion products. Per-acquisition summaries use the pooled filters.
The output directory holds the pairing receipt, pooled
and per-acquisition sweep CSVs, the 1% summary and editable PDF/PNG calibration
plots. Temporary files and caches also stay in that directory.
