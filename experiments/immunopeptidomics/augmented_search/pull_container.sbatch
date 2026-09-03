#!/usr/bin/env bash
#SBATCH --job-name=fp23-pull
#SBATCH --partition=p.hpcl94c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --nice=10000
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd006939_alphanovo_per_run_fasta/search_confirmation/slurm/%A_pull.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd006939_alphanovo_per_run_fasta/search_confirmation/slurm/%A_pull.err

set -euo pipefail

ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd006939_alphanovo_per_run_fasta/search_confirmation
IMAGE="$ROOT/tools/fragpipe-23.1.sif"
PART="$IMAGE.part.$SLURM_JOB_ID"
SOURCE='docker://fcyucn/fragpipe@sha256:1cebb59deb448a433f8faf90380cb0051f3eca60d55b8c2627d5d929e8688ebe'

if [[ -s "$IMAGE" ]]; then
    echo "[skip] $IMAGE already exists"
    exit 0
fi

trap 'rm -f "$PART"' EXIT
apptainer pull --disable-cache "$PART" "$SOURCE"
[[ -s "$PART" ]]
mv "$PART" "$IMAGE"
trap - EXIT
apptainer inspect "$IMAGE"
echo "[ok] staged $IMAGE"
