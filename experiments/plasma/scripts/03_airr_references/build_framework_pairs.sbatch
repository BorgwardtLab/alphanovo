#!/usr/bin/env bash
#SBATCH --job-name=airr_framework_pairs
#SBATCH --partition=p.hpcl94c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail

records_dir=${1:-output/plasma/airr/sequence_alignment_aa}
output_path=${2:-output/plasma/airr_framework_pairs.tsv}
uv run --no-sync python experiments/plasma/scripts/03_airr_references/build_framework_pairs.py \
    --records-dir "$records_dir" --output-path "$output_path"
