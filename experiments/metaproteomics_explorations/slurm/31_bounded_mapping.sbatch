#!/bin/bash
set -euo pipefail
umask 0007

: "${REPO:?set the repository root}"
: "${OUTPUT_ROOT:?set a fresh bounded-analysis root}"
: "${STAGE:?set all, prepare, scan, or reduce}"
: "${SLURM_CPUS_PER_TASK:?submit with an explicit CPU allocation}"

mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/tmp" "$OUTPUT_ROOT/cache" "$REPO/outputs/.mapping-tmp"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=1
# Keep forkserver socket paths below the AF_UNIX pathname limit.
export TMPDIR=/proc/self/cwd/outputs/.mapping-tmp
export SQLITE_TMPDIR="$OUTPUT_ROOT/tmp" XDG_CACHE_HOME="$OUTPUT_ROOT/cache"
export SLURM_EXPORT_ENV=ALL
unset SLURM_HINT SBATCH_HINT

case "$STAGE" in
    all)
        : "${SOURCE_ROOT:?set the completed baseline cohort root}"
        : "${EXPANDED_ROOT:?set the preserved depth-three run root}"
        : "${MEMORY_GB:?set the SQL memory budget}"
        : "${CONCURRENT_GROUPS:?set the resident shared-index group count}"
        for stage in prepare scan reduce; do
            STAGE="$stage" bash "$REPO/experiments/metaproteomics_explorations/slurm/31_bounded_mapping.sbatch"
        done
        exit 0
        ;;
    prepare)
        : "${SOURCE_ROOT:?set the completed baseline cohort root}"
        : "${EXPANDED_ROOT:?set the preserved depth-three run root}"
        : "${MEMORY_GB:?set the preparation SQL memory budget}"
        args=(prepare --source "$SOURCE_ROOT" --expanded "$EXPANDED_ROOT"
              --output "$OUTPUT_ROOT/preparation" --workers "$SLURM_CPUS_PER_TASK"
              --memory-gb "$MEMORY_GB")
        ;;
    scan)
        : "${CONCURRENT_GROUPS:?set the resident shared-index group count}"
        args=(scan --prepared "$OUTPUT_ROOT/preparation" --output "$OUTPUT_ROOT/scan"
              --workers "$SLURM_CPUS_PER_TASK" --concurrent-groups "$CONCURRENT_GROUPS")
        ;;
    reduce)
        : "${MEMORY_GB:?set the reduction SQL memory budget}"
        args=(reduce --prepared "$OUTPUT_ROOT/preparation" --scan-output "$OUTPUT_ROOT/scan"
              --output "$OUTPUT_ROOT/reduction" --workers "$SLURM_CPUS_PER_TASK"
              --memory-gb "$MEMORY_GB")
        ;;
    *)
        printf 'Unknown bounded mapping stage: %s\n' "$STAGE" >&2
        exit 2
        ;;
esac

exec srun --chdir="$REPO" --nodes=1 --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --exact --cpu-bind=none "$REPO/.venv/bin/python" \
    -m experiments.metaproteomics_explorations.package_mapping_bounded "${args[@]}"
