# Metaproteomics: adding AlphaNovo peptides to a reference search

This analysis asks whether AlphaNovo predictions recover peptides missing from a clustered gut
protein catalogue (UHGP-90). It compares a search of the reference alone (AN−) with a search that
also contains AlphaNovo candidates (AN+), tests whether candidates recur in held-out injections,
and maps the additional peptides to taxa and catalogue clusters. It produces Figure 5 and its
supplementary figures, including the standalone taxonomy wheel.

[metaproteome_workflow.py](metaproteome_workflow.py) is the entry point and [metaproteome.yaml](metaproteome.yaml) its
configuration. [metaproteome_cohort.csv](metaproteome_cohort.csv) lists the 48 acquisitions with their
prediction CSVs and mzML files. Searches run stock FragPipe through the
[shared DDA workflow](../../docs/dda_search_workflow.md) with the settings in
`config/dda_search.yaml`. [AGENTS.md](AGENTS.md) records the counting rules.

The predictions come from run 1009357 with its confidence head
(`checkpoints/1009357/model-epoch07-step115000-peprecall0.6207-shared-mass-basis-confidence-head.ckpt`),
decoded with the settings the head was fitted on: unconstrained beam search matched to the
isolation window, 10 beams, 20 returned candidates, no intensity cut, the C-to-N decoder and
fixed-length batches. One H100 decodes each acquisition:

```bash
uv run python scripts/inference.py -m hydra/launcher=slurm_mpib_h100_hpcl94g \
  'hydra.launcher.partition="p.hpcl94g,p.hpcl91"' hydra.launcher.gpus_per_node=null \
  hydra.launcher.gpus_per_task=null +hydra.launcher.gres=gpu:h100:1 hydra.launcher.cpus_per_task=18 \
  hydra.launcher.mem_gb=240 hydra.launcher.timeout_min=480 \
  inference.peak_path=<comma-separated HDFs> inference.output_path=<predictions folder> \
  inference.model.checkpoint=<checkpoint> model.decode_direction=c_to_n model.varlen=false \
  model.prediction_method=constrained model.use_constraints=false model.n_beams=10 \
  model.num_return_sequences=20 inference.precursor_match_mode=window preprocessing.min_intensity=0 \
  preprocessing.min_sequence_coverage=0 inference.save_speclib=false inference.annotation_workers=36 \
  data.dataset_type=in_memory loaders.val_batch_size=32
```

From the repository root, submit the stages:

```bash
uv run python -m experiments.metaproteomics_explorations.metaproteome_workflow
```

The workflow prints the job IDs for the submitted SLURM chain. Each stage starts once the
previous stage succeeds and requests the CPUs, memory and time in its `workflow.stages` entry.
The candidates and search stages run one array task per discovery set or search, and each search
runs its MSFragger database slices as a further array (`workflow.stages.search_slices`). To resume the
chain at a stage, set `workflow.from_stage`. To submit a single stage on existing inputs, set
`workflow.only_stage`. For one named search, use `workflow.only_stage=search workflow.search_name=all12_B`;
in a resumed chain, `workflow.search_name` limits the search stage to that search.

`inputs` keeps the predictions of each acquisition at a 5% predicted error
(`selection.predicted_error`) through the
[candidate selection](../../docs/dda_search_workflow.md#candidate-selection). A run at another level
writes to its own `figure5/predicted_error_<level>`.

The reference-only searches do not depend on the predictions, so every run links the searches in
`figure5/searches` through `reference_searches`; `reference-prepare` links them and `submit` leaves
out `reference-search`. Set `reference_searches=null` to search the references again. Rendering
requires the Arimo font.

## Terms

- **PSM**: a peptide identified in one measured spectrum. A peptide can have several PSMs.
- **Candidate**: a distinct predicted peptide (I and L treated as equal) considered for appending.
- **Ambiguity bag**: a stretch of a prediction whose residues are known but not their order.
- **Unique peptide**: a distinct peptide sequence after I/L normalization.
- **Cluster representative**: the protein UHGP-90 keeps for a cluster; the other proteins are its
  members.

## Pooled shuffled entrapment

The pooled AN+ search carries its own entrapment controls. The prepare stage pairs each pooled
candidate, including candidates with unresolved residue order, with one shuffled control that
keeps its composition, length and C-terminal residue. Controls exclude reference matches, every
sequence and mass-equivalent alternative AlphaNovo proposed, and every proposed ambiguity
pattern, at every score and beam. Pairs come from `alphanovo.entrapment.panels.build_shuffled_pairs`,
the routine of the cross-species entrapment panels; a candidate without a control after 20
rejected shuffles is searched unpaired. `search_inputs/pooled_controls.json` records the pairs and
the unpaired candidates. Each candidate sits next to its control in the FASTA, followed by their
reversed search decoys.

A PSM explained only by controls is an entrapment hit, and one explained by both a candidate and a
control is credited to neither. Neither enters the Figure 5 counts. The report stage writes
`reporting/summary/entrapment.json`: the lower, combined and paired estimates of the false
discovery proportion among paired intact candidates of 9–30 residues, at the search's 1% FDR filter
with and without requiring PSM probability ≥0.99, and the control and shared matches it excluded.

To rerun only the pooled AN+ search and the stages after it, resume at `prepare` and name the
search:

```bash
uv run python -m experiments.metaproteomics_explorations.metaproteome_workflow \
  workflow.from_stage=prepare workflow.search_name=pooled_augmented
```
