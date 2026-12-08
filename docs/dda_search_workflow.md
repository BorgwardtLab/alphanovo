# DDA search workflow

The DDA workflow shares inference, FASTA extension and stage submission with the [DIA workflow](dia_search_workflow.md) through [`config/search_stages/shared.yaml`](../config/search_stages/shared.yaml) and [`alphanovo/cli/search.py`](../alphanovo/cli/search.py); [`config/dda_search.yaml`](../config/dda_search.yaml) adds the search and analysis stages:

```mermaid
flowchart LR
    I[Inference array] --> F[Extend FASTA]
    F --> S[MSFragger search and confidence estimation]
    S --> A[Analyze accepted matches]
```

Stock FragPipe digests reference proteins and added AlphaNovo (AN) entries alike. Reference decoys are reversed proteins; AN decoys are reversed with the C-terminal residue kept, and a decoy identical to an AN target is left out. A spectral-library generation stage is unnecessary for this DDA search.

Run from the repository root:

```bash
uv run python scripts/dda_search.py \
  dda_search/dataset=cross_species \
  cross_species.species=E_coli
```

The cross-species profile uses the measured DDA acquisitions, HDF inputs, checkpoint and species proteomes used by the cross-species experiments. It defaults to `E_coli`; the profile lists the other supported species. Its output directory is separate from the entrapment experiment outputs.

Hydra composes native Submitit configuration. `workflow.executor` supplies `AutoExecutor` constructor arguments; each stage supplies native `update_parameters` arguments. The workflow submits each stage with its own `workflow.stages.<stage>` settings and an `afterok` dependency on the preceding stage. Do not add Hydra's `-m` flag. Stage resources can be changed directly:

```bash
uv run python scripts/dda_search.py \
  dda_search/dataset=cross_species \
  workflow.stages.search.cpus_per_task=64 \
  workflow.stages.search.mem_gb=128 \
  msfragger.ram_gb=96
```

SLURM-specific stage parameters use the `slurm_` prefix, such as `slurm_partition` and `slurm_array_parallelism`. Set the log directory through `workflow.executor.folder`.

Inference arrays allow four concurrent GPU tasks by default. Keep partition choices and concurrency within the cluster's current limits.

To use existing predictions, set `paths.predictions` and start at `extend_fasta`:

```bash
uv run python scripts/dda_search.py \
  dda_search/dataset=cross_species \
  'paths.predictions=[/path/to/*_predictions.csv]' \
  workflow.from_stage=extend_fasta
```

`workflow.from_stage` selects that stage and everything downstream. `workflow.only_stage` selects one stage. The available values are `inference`, `extend_fasta`, `search` and `analysis`; combine neither selector with a non-default value of the other. Starting at a later stage requires its inputs to exist. Before submitting the search stage, the workflow checks the FragPipe workflow template with its overrides (decoy tag `rev_`, MSFragger enabled) and refuses an existing `search_inputs/` or `search/` directory; move or remove them to rerun the search.

`extend_fasta` checks predictions against all configured reference FASTAs using exact sequences, resolved sequence stretches around ambiguous positions, and up to two mass-equivalent substitutions by default. It also matches a prediction that is a reference sequence plus one glycine at its start or beside a lysine or histidine, the spelling of carbamidomethyl on a peptide N-terminus or on one of these residues. The glycine takes one of the substitutions. A prediction with N-terminal pyroglutamate also matches the reference spelled with the other residue that forms it (Q or E), without a substitution. A predicted carbamidomethyl cysteine is then not read as `CG` or `GC`, since that spelling needs a free reference cysteine. Set `filter.carbamidomethyl_amines=false` for samples without alkylation. Adjust these through `filter`; include contaminants in `paths.reference_fastas` when they belong in the reference search.

The search stage builds the target/decoy FASTA, FragPipe workflow and DDA manifest. The defaults use the digestion and modifications of the DIA searches (7–30 residues, one missed cleavage, at most one variable modification, no methionine clipping or protein N-terminal acetylation) with FragPipe 22: MSFragger 4.1, MSBooster predictions, Percolator and Philosopher; mass calibration and ProteinProphet are disabled. Philosopher applies separate nominal 1% filters to peptide-spectrum matches, peptides and ions. The analysis counts target peptide-spectrum matches with reported `Probability >= 0.99` before peptide deduplication and stops on a missing or nonfinite probability. A match counts as AlphaNovo-only when every target protein it maps to is an AN entry, and an I/L-normalized peptide sequence when none of its accepted matches is credited to the reference, as in Figure 5. [`alphanovo/entrapment/accepted_psms.py`](../alphanovo/entrapment/accepted_psms.py) holds this acceptance and source-credit rule for the analysis, the entrapment experiment and Figure 5.

Installed tool paths live under `tools`. `msfragger.workflow_template` supplies the base FragPipe workflow; `msfragger.workflow_overrides` changes individual fields. `msfragger.database_slices` controls database splitting, and `msfragger.ram_gb` sets FragPipe's RAM budget within the search allocation. FragPipe searches the slices one after another. With `workflow.stages.search_slices` set, each slice runs as one task of a job array with those resources and an MSFragger heap of `msfragger.slice_ram_gb`, while the search job waits; FragPipe runs its slice script through a Python wrapper whose launcher replaces only the slice loop ([`alphanovo/utils/msfragger_slices.py`](../alphanovo/utils/msfragger_slices.py)), so the merged MSFragger outputs match a sequential search. The tasks read the search's working files, so `paths.scratch_root` must then be on storage every node can reach. MSFragger writes its outputs next to each acquisition, so the search reads acquisitions from a private directory: `paths.scratch_root` places copies and temporary search files on local scratch, which are removed after the search; without it, the search links to the acquisitions from `search/inputs/`.

Experiment code can prepare specialized candidate FASTAs and search populations, then use the same search worker with explicit `paths.target_decoy_fasta`, `paths.fragpipe_workflow` and `paths.fragpipe_manifest`. Experiment-specific discovery, entrapment estimates and Figure 5 analyses remain in their experiment modules.

`paths.output_dir` has no default; dataset profiles or an explicit override set it, so two runs never share prediction CSVs or `extended.fasta`.
The output directory contains `predictions/`, `extended.fasta`, prepared search files under `search_inputs/`, MSFragger and confidence reports under `search/`, and the summary `dda_search_report.txt`.
Permanent outputs use normal directory permissions, allowing the parent's default ACLs or the process umask to govern sharing. Temporary working directories remain private.

## Candidate selection

`uv run python -m alphanovo.cli.candidate_selection --config /path/to/candidate_selection.yaml` selects AlphaNovo predictions by their `calibrated_score`, the confidence head's probability that a prediction is right. Example configuration:

```yaml
paths:
  output_dir: /path/to/candidate_selection
acquisitions:
  sample.a: /path/to/sample.a_predictions.csv
  sample.b: /path/to/sample.b_predictions.csv
groups: {condition_a: [sample.a], condition_b: [sample.b]}
```

Each acquisition key names its own prediction CSV and becomes the `raw_name` of its accepted predictions.

Only the top prediction of each spectrum is selected, and every top prediction needs a `calibrated_score`, so the predictions must come from a checkpoint with a confidence head. The predicted error of a prediction is 1 − `calibrated_score`. The cutoff accepts top predictions from the highest calibrated score down while their mean predicted error stays at or below `predicted_error` (default 0.05), and predictions tied with the last accepted one are accepted with it. Selection reads only the predictions, so it needs no database search of the same spectra. `filtering: pooled`, the default, applies one cutoff, and `filtering: group` applies each group's own. Predictions at or above the cutoff go to `accepted_predictions.csv`, except those whose sequence is missing, blank or holds a token other than the 20 amino acids, which go to `invalid_prediction_exclusions.csv` with the reason. `thresholds.csv` reports each cutoff with the number of top predictions it saw and accepted.

To append the accepted peptides to a reference FASTA, add:

```yaml
extend_fasta:
  reference_fastas: [/path/to/reference.fasta]
  options: {}
  workers: 1
```

FASTA extension uses the already-filtered predictions and applies no additional score cutoff. It writes `extended.fasta` under `paths.output_dir`, and `options` accepts the existing `FilterOptions` settings.
