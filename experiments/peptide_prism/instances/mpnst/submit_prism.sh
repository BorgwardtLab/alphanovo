#!/usr/bin/env bash
# Submit a bounded MPNST Peptide-PRISM array, then aggregate after every task
# succeeds. Run without arguments; SLURM invokes the search and aggregate modes.
#SBATCH --job-name=prism-mpnst
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=08:00:00
set -euo pipefail

fail() {
  echo "$*" >&2
  exit 1
}

mode="${1:-submit}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config="$script_dir/config.sh"
if [[ ! -f "$config" && -n "${PRISM_REPO:-}" ]]; then
  config="$PRISM_REPO/experiments/peptide_prism/instances/mpnst/config.sh"
fi
[[ -f "$config" ]] || fail "MPNST config does not exist: $config"
source "$config"

manifest="${MANIFEST:-$PRISM_MANIFEST}"
runner="$PRISM_REPO/scripts/peptide_prism/run_prism.sh"
output_dir="${PRISM_RESULTS_DIR}${PRISM_OUT_TAG:-}"
aggregate_tsv="$PRISM_PEPTIDES_TSV"
if [[ -n "${PRISM_OUT_TAG:-}" ]]; then
  if [[ "$aggregate_tsv" == *.tsv ]]; then
    aggregate_tsv="${aggregate_tsv%.tsv}${PRISM_OUT_TAG}.tsv"
  else
    aggregate_tsv="${aggregate_tsv}${PRISM_OUT_TAG}"
  fi
fi
submitter="$(dirname "$config")/submit_prism.sh"

require_slurm_job() {
  [[ -n "${SLURM_JOB_ID:-}" ]] \
    || fail "$1 mode runs under SLURM; invoke submit_prism.sh without arguments"
}

load_prism_modules() {
  if ! type module >/dev/null 2>&1; then
    source /etc/profile.d/modules.sh 2>/dev/null \
      || source /mpcdf/soft/SLE_15/packages/x86_64/Modules/5.4.0/init/bash
  fi
  command -v java >/dev/null 2>&1 || module load "$PRISM_JAVA_MODULE"
  command -v Rscript >/dev/null 2>&1 || module load "$PRISM_R_MODULE"
}

run_search() {
  require_slurm_job search
  [[ "${SLURM_ARRAY_TASK_ID:-}" =~ ^[0-9]+$ ]] \
    || fail "SLURM_ARRAY_TASK_ID is not a non-negative integer"
  [[ "${SLURM_CPUS_PER_TASK:-}" =~ ^[1-9][0-9]*$ ]] \
    || fail "SLURM_CPUS_PER_TASK is not a positive integer"
  [[ -x "$runner" ]] || fail "Peptide-PRISM runner is not executable: $runner"
  [[ -f "$manifest" ]] || fail "manifest does not exist: $manifest"

  local manifest_row=$((SLURM_ARRAY_TASK_ID + 1))
  local rows
  mapfile -t rows < "$manifest"
  local record="${rows[$manifest_row]:-}"
  local peaks
  IFS=$'\t' read -r _ peaks <<< "$record"
  [[ -n "$peaks" ]] || fail "no peaks_csv for array task $SLURM_ARRAY_TASK_ID"

  load_prism_modules
  mkdir -p "$PRISM_LOG_DIR"
  local extra=()
  if [[ -n "${PRISM_TEST:-}" ]]; then
    extra=(-test)
  fi
  bash "$runner" "$peaks" "$output_dir" \
    -nthreads "$SLURM_CPUS_PER_TASK" "${extra[@]}"
}

run_aggregate() {
  require_slurm_job aggregate
  cd "$PRISM_REPO"
  uv run --frozen python -m alphanovo.cli.peptide_prism aggregate \
    --prism-output "$output_dir" \
    --output-tsv "$aggregate_tsv" \
    --annotation-priority "$PRISM_CATEGORIES" \
    --q "$PRISM_Q"
}

submit_pipeline() {
  [[ -z "${SLURM_JOB_ID:-}" ]] \
    || fail "run the submitter from a login node: $submitter"
  command -v sbatch >/dev/null 2>&1 || fail "sbatch is not available"
  [[ -x "$runner" ]] || fail "Peptide-PRISM runner is not executable: $runner"
  [[ -f "$manifest" ]] || fail "manifest does not exist: $manifest"
  [[ -x "$submitter" ]] || fail "submitter is not executable: $submitter"

  local rows
  mapfile -t rows < "$manifest"
  local task_count=$((${#rows[@]} - 1))
  ((task_count > 0)) || fail "manifest has no data rows: $manifest"
  local last_task=$((task_count - 1))
  local max_parallel=4
  mkdir -p "$PRISM_LOG_DIR"

  local search_submission search_job_id
  search_submission="$(
    sbatch --parsable \
      --export=ALL \
      --chdir="$PRISM_REPO" \
      --array="0-${last_task}%${max_parallel}" \
      --output="$PRISM_LOG_DIR/prism_mpnst_%A_%a.out" \
      --error="$PRISM_LOG_DIR/prism_mpnst_%A_%a.err" \
      "$submitter" search
  )"
  search_job_id="${search_submission%%;*}"
  [[ "$search_job_id" =~ ^[0-9]+$ ]] \
    || fail "sbatch returned an invalid Peptide-PRISM job ID: $search_submission"

  local aggregate_submission aggregate_job_id
  aggregate_submission="$(
    sbatch --parsable \
      --export=ALL \
      --chdir="$PRISM_REPO" \
      --dependency="afterok:$search_job_id" \
      --job-name=prism-mpnst-aggregate \
      --cpus-per-task=1 \
      --mem=4G \
      --time=00:15:00 \
      --output="$PRISM_LOG_DIR/prism_mpnst_aggregate_%j.out" \
      --error="$PRISM_LOG_DIR/prism_mpnst_aggregate_%j.err" \
      "$submitter" aggregate
  )"
  aggregate_job_id="${aggregate_submission%%;*}"
  [[ "$aggregate_job_id" =~ ^[0-9]+$ ]] \
    || fail "sbatch returned an invalid aggregation job ID: $aggregate_submission"

  printf 'Peptide-PRISM array job: %s (%d tasks, at most %d concurrent)\n' \
    "$search_job_id" "$task_count" "$max_parallel"
  printf 'Aggregation job: %s (starts after array job %s succeeds)\n' \
    "$aggregate_job_id" "$search_job_id"
}

case "$mode" in
  submit)
    submit_pipeline
    ;;
  search)
    run_search
    ;;
  aggregate)
    run_aggregate
    ;;
  *)
    fail "unknown mode '$mode'; invoke submit_prism.sh without arguments"
    ;;
esac
