# Plasma search

The 18 reference-only DDA FragPipe searches supply labels for calibrating the top prediction in each acquisition. The selected peptides extend a shared database for the paired neat-plasma DIA searches. Shuffled controls use all returned candidates for collision screening, including predictions below the selection cutoff. Each DIA search pools the 18 runs for match-between-runs.

## Select candidates and build the database

Run from the repository root. The default inputs are the archived checkpoint 861759 predictions. To use a fresh inference export, set `PLASMA_PREDICTIONS` to the directory containing its per-acquisition CSVs. Choose fresh output directories.

```bash
export PLASMA_DDA_ROOT="$PWD/output/plasma/dda"
export PLASMA_DIA_ROOT="$PWD/output/plasma/dia"
uv run python -m experiments.plasma.dda_pseudo_fdr prepare
uv run python -m experiments.plasma.dda_pseudo_fdr submit
```

`submit` queues the reference searches, per-acquisition 1% pseudo-FDR selection, and pooled FASTA extension in dependency order. Its final job produces `selection/extended.fasta`. Each acquisition’s threshold measures agreement with its available reference labels. The fixed-score historical DDA ladder comparison has its own search inputs.

On Hyde, the DDA profile requests 20 logical CPUs per acquisition. A cohort run with the same thread limit completed in 183–273 seconds per acquisition and averaged 5.3 CPUs across staging and computation. The archived reference searches used 64 or 128 engine threads. The DIA profile requests 128 logical CPUs for the pooled search. The archived expanded DIA-NN process averaged 57 logical CPUs and reached 128 at the 95th percentile. Both profiles set two threads per core and cap engine threads at the configured request, SLURM allocation and available affinity.

Compose the DIA configuration and run the control preparation after the FASTA job has completed. It recovers the selected prediction rows by acquisition, scan and beam, then writes the searched FASTA, paired modification forms, excluded targets and paired sequences under `$PLASMA_DIA_ROOT/target/`.

```bash
mkdir -p "$PLASMA_DIA_ROOT"
uv run python scripts/dia_search.py +plasma=dia_pseudo_fdr --cfg job --resolve > "$PLASMA_DIA_ROOT/config.yaml"
sbatch -p p.hpcl94c -c 32 --threads-per-core=2 --mem=96G -t 02:00:00 \
  --wrap='export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; uv run python -m experiments.plasma.scripts.02_dia_search.shuffled_entrapment prepare --config-path "$PLASMA_DIA_ROOT/config.yaml"'
```

## Search the paired DIA acquisitions

Submit the reference search with the prepared reference FASTA and the expanded search with the completed target/control FASTA. The shared Hydra entry point generates the spectral library, submits the two-pass DIA-NN search and summarizes the report. The expanded library digests reference proteins and retains candidate and control peptides intact in their supported prediction-derived modification forms.

```bash
uv run python scripts/dia_search.py +plasma=analysis \
  paths.extended_fasta="$PLASMA_DDA_ROOT/reference.fasta" paths.output_dir="$PLASMA_DIA_ROOT/search/uniprot_contaminants"
uv run python scripts/dia_search.py +plasma=dia_pseudo_fdr
```

After the expanded search, derive the eligible paired population and observed target and control peptides. The paper analyses consume the complete final report and filter each precursor observation before pooling.

```bash
uv run python -m experiments.plasma.scripts.02_dia_search.shuffled_entrapment analyze \
  --config-path "$PLASMA_DIA_ROOT/config.yaml"
```

## Compare pooled BCR search databases

Pool the annotated aligned V(D)J translations from all 18 donors. The pooled FASTA retains each distinct literal BCR sequence once in addition to the existing reference entries. DIA-NN searches it with relaxed protein inference and with protein inference disabled, using the same predicted library. Run database preparation in a CPU allocation. The example uses the archived donor FASTAs. For FASTAs rebuilt by stage 03, set `AIRR_DIR` to `$PWD/output/plasma/airr/sequence_alignment_aa`.

```bash
export BCR_ROOT="$PWD/output/plasma/pooled_bcr"
export AIRR_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/plasma/inputs/bcr_fasta/sequence_alignment_aa/current
uv run python -m experiments.plasma.scripts.01_search_spaces.build_bcr_target \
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

uv run python -m experiments.plasma.scripts.02_dia_search.pooled_bcr_comparison \
  --reference "$PLASMA_DIA_ROOT/search/uniprot_contaminants/search_LabCohort_Neat_diann" \
  --bcr-relaxed "$BCR_ROOT/relaxed/search_LabCohort_Neat_diann" \
  --bcr-disabled "$BCR_ROOT/disabled/search_LabCohort_Neat_diann" \
  --output "$BCR_ROOT/comparison.tsv"
```

The comparison reads each search’s first-pass report, empirical library, final report and log. For the historical replay, the shared plasma data directory contains the complete relaxed BCR search. The complete disabled run, including its empirical library, is in the preserved worktree under `output/plasma_bcr_search_runs/20260925T122120Z/no_protein_inference_20260928T083939Z/search_LabCohort_Neat_diann/`.
