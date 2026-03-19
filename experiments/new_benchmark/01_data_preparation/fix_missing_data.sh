#!/bin/bash
#SBATCH --job-name=fix_missing_data
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

DATA_ROOT="/fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data"
cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat_new_benchmark

echo "=== 1. Unzip herceptin raw files ==="
HERCEPTIN_DIR="${DATA_ROOT}/herceptin/raw_data"
unzip -o -j "${HERCEPTIN_DIR}/01-RawData.zip" '*.raw' -d "${HERCEPTIN_DIR}/"
echo "Herceptin raw files extracted."

echo ""
echo "=== 2. Download C. elegans raw files from PXD014877 ==="
CELEGANS_DIR="${DATA_ROOT}/c_elegans/raw_data"
mkdir -p "${CELEGANS_DIR}"
uv run --with pridepy python -c "
from pridepy.files.files import Files
f = Files()
f.download_all_raw_files(
    'PXD014877',
    '${CELEGANS_DIR}',
    skip_if_downloaded_already=True,
    protocol='ftp',
    aspera_maximum_bandwidth='200M',
    checksum_check=False,
)
"
echo "C. elegans download complete."

echo ""
echo "=== 3. Download snake venomics FASTA (Serpentes taxon 8570) ==="
uv run --with pridepy python experiments/new_benchmark/01_data_preparation/download_winnow_datasets.py download --dataset snake_venomics
echo "Snake venomics FASTA download complete."
