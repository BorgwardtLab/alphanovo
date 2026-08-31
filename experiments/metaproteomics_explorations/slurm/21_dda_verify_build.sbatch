#!/bin/bash -l
#SBATCH --job-name=mp_verify_build
#SBATCH --partition=p.hpcl94c
# extend_fasta is single-threaded Python: the uhgp90 build measured 89% of ONE core over
# 1h39 and peaked at 39.9 GB, so 16 cores / 180 GB was ~15 cores idle and 4.5x the memory.
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail

# Appends the cohort's novel de novo peptides to the UHGP-90 reference, then formats the
# result as a philosopher target+decoy database. Memory-heavy: extend_fasta parses the
# 5.11 GB reference into a dict and Aho-Corasick-searches ~1.9M peptides plus their
# mass-equivalent variants against it.
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
SPACE="${SPACE:-uhgp90}"
cd "$REPO"

/usr/bin/time -v uv run --no-sync python -m experiments.metaproteomics_explorations.dda_verification \
    build-fasta --space "$SPACE" --output-root "$OUTPUT_ROOT"

/usr/bin/time -v uv run --no-sync python -m experiments.metaproteomics_explorations.dda_verification \
    add-decoys --space "$SPACE" --output-root "$OUTPUT_ROOT"
