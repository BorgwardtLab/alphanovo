#!/bin/bash
#SBATCH --job-name=instanovo
#SBATCH --partition=p.hpcl94g
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=instanovo_%j.out
#SBATCH --error=instanovo_%j.err

set -euo pipefail

MZML_DIR="${1:?Usage: sbatch run_instanovo.sh <mzml_dir> <output_dir> [env_dir]}"
OUT_DIR="${2:?Usage: sbatch run_instanovo.sh <mzml_dir> <output_dir> [env_dir]}"
ENV_DIR="${3:-}"

if [ -z "$ENV_DIR" ]; then
    echo "No env_dir provided. Create one with:"
    echo "  uv venv <env_dir> && source <env_dir>/bin/activate && uv pip install instanovo==1.2.2"
    exit 1
fi

source "$ENV_DIR/bin/activate"
mkdir -p "$OUT_DIR"

for mzml_file in "$MZML_DIR"/*.mzML; do
    basename=$(basename "$mzml_file" .mzML)
    out_file="$OUT_DIR/${basename}_instanovo.csv"
    if [ -f "$out_file" ]; then
        echo "Skipping $basename (output exists)"
        continue
    fi
    echo "Processing $basename ..."
    instanovo predict \
        --data-path "$mzml_file" \
        --output-path "$out_file" \
        --instanovo-model instanovo-v1.2.0 \
        --no-refinement \
        --denovo
    echo "Done with $basename"
done

echo "All InstaNovo predictions complete."
