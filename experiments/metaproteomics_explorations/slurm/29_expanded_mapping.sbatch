#!/bin/bash
set -euo pipefail
umask 0007

: "${REPO:?set the repository root}"
: "${OUTPUT_ROOT:?set a fresh expanded-analysis root}"
: "${STAGE:?set prepare, scan, or reduce}"
: "${SLURM_CPUS_PER_TASK:?submit with an explicit CPU allocation}"

mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/tmp" "$OUTPUT_ROOT/cache" "$REPO/outputs/.mapping-tmp"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export POLARS_MAX_THREADS=1
# AF_UNIX forkserver sockets need a short pathname on the shared filesystem.
export TMPDIR=/proc/self/cwd/outputs/.mapping-tmp
export SQLITE_TMPDIR="$OUTPUT_ROOT/tmp"
export XDG_CACHE_HOME="$OUTPUT_ROOT/cache"
export SLURM_EXPORT_ENV=ALL
unset SLURM_HINT SBATCH_HINT

case "$STAGE" in
    prepare)
        : "${SOURCE_ROOT:?set the completed source cohort root}"
        : "${QUERY_GROUPS:?set the measured query-group count}"
        : "${MEMORY_GB:?set the preparation SQL memory budget}"
        args=(prepare --source "$SOURCE_ROOT" --output "$OUTPUT_ROOT/preparation"
              --workers "$SLURM_CPUS_PER_TASK" --query-groups "$QUERY_GROUPS" --memory-gb "$MEMORY_GB")
        ;;
    scan)
        : "${CONCURRENT_GROUPS:?set the resident shared-index group count}"
        args=(scan --prepared "$OUTPUT_ROOT/preparation" --output "$OUTPUT_ROOT/scan"
              --workers "$SLURM_CPUS_PER_TASK" --concurrent-groups "$CONCURRENT_GROUPS")
        ;;
    reduce)
        : "${MEMORY_GB:?set the reduction SQL memory budget}"
        args=(reduce --prepared "$OUTPUT_ROOT/preparation" --scan-output "$OUTPUT_ROOT/scan"
              --output "$OUTPUT_ROOT/reduction" --scratch-root "$OUTPUT_ROOT/scratch"
              --threads "$SLURM_CPUS_PER_TASK" --memory-gb "$MEMORY_GB")
        ;;
    *)
        printf 'Unknown expanded mapping stage: %s\n' "$STAGE" >&2
        exit 2
        ;;
esac

exec srun --chdir="$REPO" --nodes=1 --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --exact --cpu-bind=none "$REPO/.venv/bin/python" \
    -m experiments.metaproteomics_explorations.package_mapping_expanded "${args[@]}"
