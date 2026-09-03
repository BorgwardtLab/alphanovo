#!/bin/bash
#SBATCH --job-name=bench_casanovo_five
#SBATCH --partition=p.hpcl91,p.hpcl94g
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/casanovo_five_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/casanovo_five_%j.err
set -euo pipefail
export PATH="/fs/home/hartout/.pixi/bin:$PATH"
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
MANIFEST=experiments/benchmark/envs/pixi.toml
CKPT=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/models/casanovo/casanovo_orbitrap_v5-2-0.ckpt
# v0.8, matching config/datasets.yaml. The v0.7 filtered_validation_mgf was a
# different snapshot from the HDF AlphaNovo scores, which leaked N_crassa and
# Phaeodactylum; do not point this back at v0.7.
MGFDIR=/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/filtered_validation_mgf
OUT=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/predictions/Casanovo/five_deleaked
mkdir -p "$OUT"
for mgf in "$MGFDIR"/*.mgf; do
  sp=$(basename "$mgf" .mgf)
  echo "=== casanovo on $sp ==="
  pixi run --manifest-path "$MANIFEST" -e casanovo \
    bash experiments/benchmark/model_runners/casanovo/run.sh "$mgf" "$OUT/$sp.mztab" "$CKPT"
done
echo "=== done; outputs: ==="; ls -la "$OUT"
