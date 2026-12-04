# Plasma search

Each acquisition's top predictions are accepted from the highest calibrated score down while their mean predicted error stays at or below 5%. The 18 reference-only DDA FragPipe searches supply labels that remove accepted predictions they contradict. The selected peptides extend a shared database for the paired neat-plasma DIA searches. Shuffled controls use all returned candidates for collision screening, including predictions below the selection cutoff. Each DIA search pools the 18 runs for match-between-runs.

## Select candidates and build the database

Run from the repository root. The default inputs are the checkpoint 1009357 predictions in the shared reference. To use a fresh inference export, set `PLASMA_PREDICTIONS` to the directory containing its per-acquisition CSVs. Without the two exports below, the runs write into the shared reference (`$PLASMA_ROOT/dda` and `$PLASMA_ROOT/dia`); move its previous `dda/` and `dia/` into `$PLASMA_ROOT/archive/<date>_<checkpoint>/` first. Export fresh directories, as here, to keep the reference unchanged.

```bash
export PLASMA_DDA_ROOT="$PWD/output/plasma/dda"
export PLASMA_DIA_ROOT="$PWD/output/plasma/dia"
uv run python -m experiments.plasma.dda_selection prepare
uv run python -m experiments.plasma.dda_selection submit
```

`submit` queues the reference searches, per-acquisition candidate selection, and pooled FASTA extension in dependency order. The FASTA job produces `selection/extended.fasta` and `selection/extended.reference_forms.tsv`, the reference spellings that explain predictions in the forms the predictions are read as. Each acquisition's threshold reports agreement with its available reference labels. The fixed-score historical DDA ladder comparison has its own search inputs.

Compose the DIA configuration and run the control preparation after the FASTA job has completed. It recovers the selected prediction rows by acquisition, scan and beam, then writes the searched FASTA, paired modification forms, excluded targets and paired sequences under `$PLASMA_DIA_ROOT/target/`. The same shuffling pass pairs every reference spelling of `extended.reference_forms.tsv` with a control appended as `entrap_reference_form_<n>`, and `reference_form_pairs.tsv` lists each reference form beside the form its control carries.

```bash
mkdir -p "$PLASMA_DIA_ROOT"
uv run python scripts/dia_search.py +plasma=dia_entrapment --cfg job --resolve > "$PLASMA_DIA_ROOT/config.yaml"
uv run python -m experiments.plasma.stages --group controls --config "$PLASMA_DIA_ROOT/config.yaml"
```

## Search the paired DIA acquisitions

Submit the reference search with the prepared reference FASTA and the expanded search with the completed target/control FASTA. The shared Hydra entry point generates the spectral library, submits the two-pass DIA-NN search and summarizes the report. The expanded library digests reference proteins, adds the reference forms to the reference proteins that contain them, and retains candidate and control peptides intact in their supported prediction-derived modification forms. `speclib.reference_forms.tsv` marks the reference forms that the reference digestion writes anyway (`in_digest`).

```bash
uv run python scripts/dia_search.py +plasma=analysis \
  paths.extended_fasta="$PLASMA_DDA_ROOT/reference.fasta" paths.output_dir="$PLASMA_DIA_ROOT/search/uniprot_contaminants"
uv run python scripts/dia_search.py +plasma=dia_entrapment
```

After the expanded search, derive the eligible paired population and observed target and control peptides. `fdp.tsv` holds one set of rows per `panel`: `alphanovo` for the appended peptides, and `reference_forms` for the reference forms outside the reference digestion, matched by peptidoform, with their controls. The paper analyses consume the complete final report and filter each precursor observation before pooling.

```bash
uv run python -m experiments.plasma.dia_search.shuffled_entrapment analyze \
  --config-path "$PLASMA_DIA_ROOT/config.yaml"
```

`peptidoforms` counts the distinct peptidoforms of the expanded library by origin and reports the appended peptides and the reference forms outside the reference digestion as shares of the reference before AlphaNovo, for the search-space paragraph.

```bash
uv run python -m experiments.plasma.dia_search.shuffled_entrapment peptidoforms \
  --config-path "$PLASMA_DIA_ROOT/config.yaml" --output "$PLASMA_DIA_ROOT/fdp/peptidoforms.json"
```

## Compare pooled BCR search databases

Pool the annotated aligned V(D)J translations from all 18 donors. The pooled FASTA retains each distinct literal BCR sequence once in addition to the existing reference entries. DIA-NN searches it with relaxed protein inference and with protein inference disabled, using the same predicted library. Run database preparation in a CPU allocation. The example uses the archived donor FASTAs. For regenerated FASTAs, set `AIRR_DIR` to the configured `bcr.fasta.sequence_alignment_aa` directory.

```bash
export BCR_ROOT="$PWD/output/plasma/pooled_bcr"
export AIRR_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/plasma/inputs/bcr_fasta/sequence_alignment_aa/current
uv run python -m experiments.plasma.dia_search.build_bcr_target \
  --airr-dir "$AIRR_DIR" --reference-fasta "$PLASMA_DDA_ROOT/reference.fasta" --output-dir "$BCR_ROOT/target"

uv run python scripts/dia_search.py +plasma=analysis \
  paths.extended_fasta="$BCR_ROOT/target/uniprot_contaminants_bcr.fasta" paths.output_dir="$BCR_ROOT/relaxed" \
  workflow.stages.speclib.mem_gb=384 workflow.stages.search.mem_gb=256
```

Once the relaxed run’s predicted library exists, submit the second search against that library.

```bash
uv run python scripts/dia_search.py +plasma=analysis \
  paths.extended_fasta="$BCR_ROOT/target/uniprot_contaminants_bcr.fasta" paths.output_dir="$BCR_ROOT/disabled" \
  paths.spectral_library="$BCR_ROOT/relaxed/speclib.tsv" workflow.from_stage=inference workflow.only_stage=search \
  diann.protein_inference=disabled workflow.stages.search.mem_gb=256

uv run python -m experiments.plasma.dia_search.pooled_bcr_comparison \
  --config-path "$PLASMA_DIA_ROOT/config.yaml" \
  --reference "$PLASMA_DIA_ROOT/search/uniprot_contaminants/search_LabCohort_Neat_diann" \
  --bcr-relaxed "$BCR_ROOT/relaxed/search_LabCohort_Neat_diann" \
  --bcr-disabled "$BCR_ROOT/disabled/search_LabCohort_Neat_diann" \
  --output "$BCR_ROOT/comparison.tsv"
```

The comparison reads each search’s first-pass report, empirical library, final report and log. For the historical replay, the shared plasma data directory contains the complete relaxed BCR search. The complete disabled run, including its empirical library, is in the preserved worktree under `output/plasma_bcr_search_runs/20260925T122120Z/no_protein_inference_20260928T083939Z/search_LabCohort_Neat_diann/`.
