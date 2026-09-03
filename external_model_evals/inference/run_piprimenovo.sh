#!/bin/bash
#SBATCH --job-name=piprimenovo
#SBATCH --partition=p.hpcl94g
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=piprimenovo_%j.out
#SBATCH --error=piprimenovo_%j.err

set -euo pipefail

MGF_DIR="${1:?Usage: sbatch run_piprimenovo.sh <mgf_dir> <output_dir> <env_dir>}"
OUT_DIR="${2:?Usage: sbatch run_piprimenovo.sh <mgf_dir> <output_dir> <env_dir>}"
ENV_DIR="${3:?Usage: sbatch run_piprimenovo.sh <mgf_dir> <output_dir> <env_dir>}"

PYTHON="$ENV_DIR/bin/python"
REPO_DIR="$ENV_DIR/pi-PrimeNovo"

if [ ! -f "$PYTHON" ]; then
    echo "PiPrimeNovo env not found at $ENV_DIR"
    exit 1
fi
if [ ! -d "$REPO_DIR" ]; then
    echo "PiPrimeNovo repo not found at $REPO_DIR"
    echo "Clone it into the env dir: git clone <repo_url> $REPO_DIR"
    exit 1
fi

mkdir -p "$OUT_DIR"
cd "$REPO_DIR"

for mgf_file in "$MGF_DIR"/*.mgf; do
    basename=$(basename "$mgf_file" .mgf)
    out_file="$OUT_DIR/${basename}_piprimenovo.tsv"
    if [ -f "$out_file" ]; then
        echo "Skipping $basename (output exists)"
        continue
    fi
    echo "Processing $basename ..."

    "$PYTHON" -m PrimeNovo.PrimeNovo \
        --mode=denovo \
        --peak_path="$mgf_file" \
        --model="$REPO_DIR/model_massive.ckpt" \
        --output="$OUT_DIR/${basename}_piprimenovo"

    if [ -f "$OUT_DIR/${basename}_piprimenovo.csv" ]; then
        echo "Output saved to ${basename}_piprimenovo.csv"
    elif [ -f denovo.tsv ]; then
        mv denovo.tsv "$out_file"
        echo "Output saved to ${basename}_piprimenovo.tsv"
    fi

    echo "Done with $basename"
done

echo "All PiPrime Novo predictions complete."
