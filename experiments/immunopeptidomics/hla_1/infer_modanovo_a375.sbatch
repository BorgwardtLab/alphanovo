#!/bin/bash
#SBATCH -J moda375
# Full-card H100 only: on a MIG slice (`h100_pcie_2g.20gb`) Modanovo dies with SIGFPE during setup, so the
# GRES type is pinned rather than left as a bare `gpu:1` that SLURM can satisfy with a partition.
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
# Per-file Modanovo inference via the benchmark-suite pixi env (pinned depthcharge/modanovo, torch 2.10).
# That env is robust on the sparse A375 3ms spectra that segfault the older venv build, so no min-peaks
# pre-filtering is needed there and the full MGFs are used; the PXD006939 unlabelled populations do filter
# first (see infer_external.sh). Output is a Casanovo-style mzTab whose PSM_ID carries the MGF `Index=`,
# which external_to_predictions.py `modanovo` maps back to spec_idx. One MGF per array task.
# Env: MGF_DIR, WORK.
set -euo pipefail
# The benchmark-suite envs share ONE manifest with a feature per model; there is no per-model pixi.toml.
ENVS=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite/experiments/benchmark/envs
CKPT=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/models/modanovo/modanovo_model.ckpt
TASK=$SLURM_ARRAY_TASK_ID

mapfile -t MGFS < <(ls "$MGF_DIR"/*.mgf | sort)
MGF="${MGFS[$TASK]}"
echo "task $TASK -> $(basename "$MGF")"
mkdir -p "$WORK/modanovo"
out="$WORK/modanovo/grp$TASK.mztab"
if [ ! -s "$out" ]; then
  pixi run --manifest-path "$ENVS/pixi.toml" -e modanovo bash -lc \
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 modanovo sequence -o '$out' --model '$CKPT' '$MGF'"
fi
echo "task $TASK done $(date +%T)"
