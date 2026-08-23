#!/usr/bin/env bash
# Measure the unexplained plasma peptides against every searched source.
#
# CPU-only, so p.hpcl94c. Three costs, in the order they bite:
#
# 1. Query expansion. Every peptide becomes itself plus every string one mass-equivalent
#    substitution away, about 37 of them, so the pool of 26,830 turns into roughly a million
#    search strings per pool and two Aho-Corasick automata are held for the whole run. This is
#    the memory floor and it is new; the automata and the two variant indices dominate the
#    24 GB the previous Ile/Leu-only version needed.
# 2. The seeded distance and run scan, once per expanded query against each of the seven protein
#    databases. Independent per peptide, so it forks over --cpus-per-task. This is the wall-clock
#    floor: expansion multiplies it by about 37.
# 3. The repertoires. Their exact pass is one linear scan of each donor's records and cheap, but
#    their seeded scan runs on the peptide alone -- see run_ladder -- so it costs what it always
#    did.
#
# Index memory is 17 bytes per residue for codes, sorted seeds and positions plus the argsort
# workspace, so the 210 Mres Swiss-Prot option needs roughly 8 GB and the 1.1 GB of repertoire
# FASTAs peak near 4 GB each as they are loaded one donor at a time.
#
# Measured on job 5755456, the full pool against all seven protein databases and 18 repertoires:
# 16 min 31 s wall, 3.26 GB peak RSS, 32 cores, 888,754 search strings for the observed pool and
# 890,592 for the null. Expansion cost about ten of those minutes; the Ile/Leu-only predecessor ran
# in 6 min 39 s. The ceilings below leave room for a larger pool, not for this one.
#
# Usage:
#   sbatch experiments/plasma/run_unknown_pool.sbatch
#   DB_DIR=/some/other/dir sbatch experiments/plasma/run_unknown_pool.sbatch
#
# Fetch the extra databases once first:
#   runs/plasma/unknown/fetch_databases.sh
#SBATCH --job-name=plasma-unknown-pool
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
set -euo pipefail

FIGURE_DATA="${FIGURE_DATA:-/fs/pool/pool-mann-borgwardt/alphanovo/figure_data}"
COHORT_ROOT="${COHORT_ROOT:-$FIGURE_DATA/dia_search/lab_cohort_holdout_per_run_mass_equiv}"
REFERENCE_FASTA="${REFERENCE_FASTA:-/fs/pool/pool-mann-projects/Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/03_DIANN_output/20230606_Human_SwissProt_Isoforms_FASTA.fasta}"
IG_MANIFEST="${IG_MANIFEST:-$FIGURE_DATA/peptide_prism/plasma_ig_fasta/ig_fasta_manifest.tsv}"
DB_DIR="${DB_DIR:-runs/plasma/unknown}"
OUT_DIR="${OUT_DIR:-$DB_DIR/final}"
ORIGIN="${ORIGIN:-unassigned}"

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"

# Never silently overwrite a frozen table: a rerun goes to a fresh directory or fails.
if [ -e "$OUT_DIR" ]; then
  echo "output directory already exists: $OUT_DIR" >&2
  exit 1
fi

for name in contaminants.fasta thisp_contaminant.fasta ig_germline_nt.fasta chess.protein.fa \
  nuorfdb.fasta apd_plasma.fasta; do
  if [ ! -s "$DB_DIR/$name" ]; then
    echo "missing database $DB_DIR/$name; run $DB_DIR/fetch_databases.sh first" >&2
    exit 1
  fi
done

echo "start=$(date -Is) cpus=${SLURM_CPUS_PER_TASK:-?} node=$(hostname)"
uv run --frozen python experiments/plasma/unknown_pool.py ladder \
  --origins "$COHORT_ROOT/personal_origins/peptide_origins.tsv" \
  --search-dir "$COHORT_ROOT/combined_search_diann" \
  --reference-fasta "$REFERENCE_FASTA" \
  --ig-manifest "$IG_MANIFEST" \
  --source "contaminant_uniprot=$DB_DIR/contaminants.fasta" \
  --source "contaminant_curated=$DB_DIR/thisp_contaminant.fasta" \
  --source "ig_germline:nt=$DB_DIR/ig_germline_nt.fasta" \
  --source "isoform_chess=$DB_DIR/chess.protein.fa" \
  --source "ncorf_nuorfdb=$DB_DIR/nuorfdb.fasta" \
  --source "observed_plasma=$DB_DIR/apd_plasma.fasta" \
  --out-dir "$OUT_DIR" \
  --origin "$ORIGIN"

uv run --frozen python experiments/plasma/unknown_pool.py report --in-dir "$OUT_DIR" \
  | tee "$OUT_DIR/report.txt"
echo "done end=$(date -Is)"
