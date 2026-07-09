#!/bin/bash
#SBATCH -J moda375
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
# Per-file Modanovo inference for the A375 gradients via the benchmark-suite pixi env (pinned
# depthcharge/modanovo, torch 2.10). That env is robust on the sparse A375 3ms spectra that segfault
# the older venv build, so no min-peaks pre-filtering is needed and the full MGFs are used. Output is a
# Casanovo-style mzTab whose PSM_ID carries the MGF `Index=`, which external_to_predictions.py `modanovo`
# maps back to spec_idx. One MGF per array task. Env: MGF_DIR, WORK.
set -euo pipefail
MD=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite/experiments/benchmark/envs/modanovo
CKPT=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/models/modanovo/modanovo_model.ckpt
TASK=$SLURM_ARRAY_TASK_ID

mapfile -t MGFS < <(ls "$MGF_DIR"/*.mgf | sort)
MGF="${MGFS[$TASK]}"
echo "task $TASK -> $(basename "$MGF")"
mkdir -p "$WORK/modanovo"
out="$WORK/modanovo/grp$TASK.mztab"
if [ ! -s "$out" ]; then
  pixi run --manifest-path "$MD/pixi.toml" bash -lc \
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 modanovo sequence -o '$out' --model '$CKPT' '$MGF'"
fi
echo "task $TASK done $(date +%T)"
