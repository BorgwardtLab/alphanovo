#!/bin/bash -l
#SBATCH --job-name=mp_isobaric_taxonomy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs/%x_%j.log
set -euo pipefail
: "${REPO:?set AlphaNovo checkout}"
: "${OUTPUT_ROOT:?set canonical experiment root}"
source "$REPO/experiments/metaproteomics_explorations/slurm/artifact_environment.sh"
: "${STAGE:?set prepare, plan, map, or merge}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$REPO"
case "$STAGE" in
  prepare)
    : "${UNIREF_FASTA:?set complete UniRef100 FASTA}"
    : "${NODES:?set NCBI nodes.dmp}"
    : "${NAMES:?set NCBI names.dmp from the same dump}"
    uv run --no-sync python -m experiments.metaproteomics_explorations.species_contribution prepare \
      --output-root "$OUTPUT_ROOT" --uniref-fasta "$UNIREF_FASTA" \
      --nodes "$NODES" --names "$NAMES"
    ;;
  plan)
    : "${QUERY_SHARDS:?set query shard count}"
    : "${REFERENCE_PARTITIONS:?set reference byte partition count}"
    : "${SLURM_CPUS_PER_TASK:?allocate provenance validation CPUs}"
    uv run --no-sync python -m experiments.metaproteomics_explorations.species_contribution plan \
      --output-root "$OUTPUT_ROOT" --query-shards "$QUERY_SHARDS" \
      --reference-partitions "$REFERENCE_PARTITIONS" --validation-workers "$SLURM_CPUS_PER_TASK"
    ;;
  map)
    if [[ -v SLURM_ARRAY_JOB_ID || -v SLURM_ARRAY_TASK_ID ]]; then
      echo "map requires one multi-CPU job, not a SLURM array" >&2
      exit 2
    fi
    : "${SLURM_CPUS_PER_TASK:?allocate one CPU per mapping worker}"
    # Login-shell hints can conflict with explicit thread binding and SMT allocation.
    env -u SLURM_HINT srun --nodelist="$SLURMD_NODENAME" --nodes=1 --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
      --exact --cpu-bind=verbose,threads \
      uv run --no-sync python -m experiments.metaproteomics_explorations.isobaric_workers \
      --output-root "$OUTPUT_ROOT" --workers "$SLURM_CPUS_PER_TASK"
    ;;
  merge)
    : "${BASELINE_COMPARISON:?set completed independent AN- comparison directory}"
    uv run --no-sync python -m experiments.metaproteomics_explorations.species_contribution merge \
      --output-root "$OUTPUT_ROOT" --baseline-comparison "$BASELINE_COMPARISON"
    ;;
  *) echo "invalid STAGE: $STAGE" >&2; exit 2 ;;
esac
