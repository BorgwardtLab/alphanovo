#!/bin/bash
# Faithful RNoVA (k=0) over a subset of PXD006939 HLA-I MGFs, packed N-per-GPU.
# Defaults target 2x H100 (p.hpcl91, PACK=7). Override via env for L40S:
#   PACK=5 NGPU=6 sbatch --partition=p.hpcl93 --gres=gpu:l40s:1 --array=0-5%6 rnova_hla.sbatch
# Keep NGPU == the --array width. Size PACK from MEASURED per-process VRAM (~10.5GB),
# leaving >=20% headroom -- OOM-retry cannot rescue a persistently-full GPU.
#SBATCH --job-name=rnova_hla
#SBATCH --array=0-1%2
#SBATCH --partition=p.hpcl91
#SBATCH --qos=normal
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=48:00:00
#SBATCH --nice=0
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/rnova_subset_predictions/logs/rnovaHLA_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/rnova_subset_predictions/logs/rnovaHLA_%A_%a.err
set -uo pipefail

# SLURM copies the batch script to a node-local spool dir, so BASH_SOURCE/$0 do NOT
# point at the repo -- the path must be absolute (override with REPO=... sbatch ...).
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite}"
MANIFEST="$REPO/experiments/benchmark/envs/pixi.toml"
WORKER="$REPO/experiments/benchmark/envs/rnova/hla/run_one_hla.sh"

# Persistent RNovA pipeline + checkpoints (canonical-mass guard, k=0). ~990MB, not in git.
# MUST live on the same filesystem as TMPDIR (both lv11) so the worker can hardlink it
# per-process instead of copying 990MB each time.
FIX="${FIX:-/fs/pool/pool-hartout/rnova_fix}"
MGFDIR="${MGFDIR:-/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/MGF}"
OUT="${OUT:-/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/rnova_subset_predictions}"

NFILES="${NFILES:-48}"   # subset cap (HLA-I files); worker skips already-done outputs
PACK="${PACK:-6}"        # processes/GPU. MEASURED ~10.5GB each on big HLA files:
                         # 6*10.5=63GB of 80GB (H100). PACK=7 hits 73.8/80 and OOM-fails files.
NGPU="${NGPU:-2}"        # must match the --array width

mkdir -p "$OUT/logs"

mapfile -t FOUND < <(find "$MGFDIR" -maxdepth 1 -iname "*HLApI[_.]*.mgf" ! -iname "*HLApII*" 2>/dev/null | sort | head -n "$NFILES")
# Drop already-finished files BEFORE the round-robin, so the remaining work splits evenly
# across tasks (slicing the full list would skew the split by index parity).
ALL=()
for f in "${FOUND[@]}"; do
  stem="$(basename "$f" .mgf)"
  [ -s "$OUT/${stem}_rnova_denovo_seq.csv" ] || ALL+=("$f")
done
MINE=()
for i in "${!ALL[@]}"; do
  if (( i % NGPU == SLURM_ARRAY_TASK_ID )); then MINE+=("${ALL[$i]}"); fi
done
echo "task $SLURM_ARRAY_TASK_ID: ${#MINE[@]} of ${#ALL[@]} files, PACK=$PACK, node=$(hostname), GPU=$CUDA_VISIBLE_DEVICES"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
printf '%s\0' "${MINE[@]}" | pixi run --manifest-path "$MANIFEST" -e rnova bash -lc '
  xargs -0 -P '"$PACK"' -I{} bash "'"$WORKER"'" {} "'"$OUT"'" "'"$FIX"'"
'
echo "[$(date)] task $SLURM_ARRAY_TASK_ID complete: $(ls "$OUT"/*.csv 2>/dev/null | wc -l) csv total in $OUT"
