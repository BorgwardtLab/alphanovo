#!/usr/bin/env bash
# Submit the 18 plasma DDA acquisitions with the shared Hydra inference entry point.
# Run at the repository root. Override PLASMA_DDA_HDF, PLASMA_CHECKPOINT and
# PLASMA_PREDICTIONS to select other input locations or an output directory.
set -euo pipefail
directory=${PLASMA_DDA_HDF:-/fs/pool/pool-mann-projects/Lebedev/plasma_unconstrained_window_20261112/hdf_isowin}
shopt -s nullglob
inputs=("$directory"/*.hdf)
if ((${#inputs[@]} == 0)); then
    echo "No DDA HDF files in $directory" >&2
    exit 1
fi
printf -v sweep '"%s",' "${inputs[@]}"
exec uv run python -m scripts.inference --multirun +plasma=inference \
    "inference.peak_path=${sweep%,}" \
    hydra/launcher=slurm_mpib_h100_hpcl91 \
    hydra.launcher.gpus_per_node=1 hydra.launcher.gpus_per_task=1 \
    hydra.launcher.mem_gb=416 hydra.launcher.cpus_per_task=8 \
    hydra.launcher.timeout_min=240 hydra.launcher.array_parallelism=2 \
    'hydra.sweep.dir=output/plasma/inference_runs/${now:%Y-%m-%d_%H-%M-%S}' \
    'hydra.sweep.subdir=${hydra.job.num}' 'logs.path=${hydra:runtime.output_dir}' "$@"
