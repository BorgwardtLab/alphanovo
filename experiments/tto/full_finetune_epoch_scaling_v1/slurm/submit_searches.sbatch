#!/usr/bin/bash
#SBATCH --job-name=tto-epoch-submit-dia
#SBATCH --partition=p.hpcl92
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1/slurm/%j_submit_searches.out

set -euo pipefail
WORKTREE=${SLURM_SUBMIT_DIR:?}
DIA_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1/dia_union_8condition
CONDITIONS=(C11 C12 D1 D2 C7 C8 C9 C10)
SEARCH_IDS=()
cd "$WORKTREE"
for CONDITION in "${CONDITIONS[@]}"; do
  CONDITION_ROOT="$DIA_ROOT/conditions/$CONDITION"
  mkdir -p "$CONDITION_ROOT"
  ln -sfn "$DIA_ROOT/speclib.tsv" "$CONDITION_ROOT/speclib.tsv"
  ln -sfn "$DIA_ROOT/extended.fasta" "$CONDITION_ROOT/extended.fasta"
  uv run --no-sync python scripts/dia_search.py \
    dia_search/dataset=humanp1 \
    workflow.only_stage=search \
    workflow.stages.search.launcher.partition=p.hpcl92 \
    "workflow.stages.search.launcher.name=tto-epoch-$CONDITION-dia" \
    "paths.output_dir=$CONDITION_ROOT" \
    "paths.dia_files=$DIA_ROOT/filelists/HumanP1_${CONDITION}_DIA.csv"
  SEARCH_ID=$(uv run --no-sync python -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["job_ids"]["search"])' \
    "$CONDITION_ROOT/dia_search_submission.json")
  SEARCH_IDS+=("$SEARCH_ID")
done
SEARCH_DEPENDENCIES=$(IFS=:; echo "${SEARCH_IDS[*]}")
ANALYZE_ID=$(sbatch --parsable \
  --dependency="afterok:$SEARCH_DEPENDENCIES" \
  experiments/tto/full_finetune_epoch_scaling_v1/slurm/analyze.sbatch)
AGGREGATE_ID=$(sbatch --parsable \
  --dependency="afterok:$ANALYZE_ID" \
  experiments/tto/full_finetune_epoch_scaling_v1/slurm/aggregate_and_rank.sbatch)
printf 'search_job_ids=%s\nanalyze_job_id=%s\naggregate_job_id=%s\n' \
  "$SEARCH_DEPENDENCIES" "$ANALYZE_ID" "$AGGREGATE_ID" > "$DIA_ROOT/dia_job_chain.txt"
