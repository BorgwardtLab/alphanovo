#!/bin/bash
# Re-estimate each donor's Extra (IG) stratum against a composition-preserving repertoire
# null. One task per donor, reading the same manifest_ig.tsv the -extra search used, so a
# donor is always cross-checked against the repertoire it was actually searched against.
# Submit after run_prism_ig.sbatch has finished:
#   MANIFEST=$IG_FASTA_DIR/manifest_ig.tsv OUT_DIR=$TABLES_DIR/ig_permutation_null \
#     sbatch --array=0-17 experiments/peptide_prism/run_ig_null.sbatch
#SBATCH --job-name=ig_null
#SBATCH --partition=p.hpcl94c,p.hpcl93
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs/ignull_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs/ignull_%A_%a.err
# Sized from measurement. One replicate over Ind8's 19.7M residues costs 0.441 s, so the
# deepest repertoire (586,838 sequences, about 64M residues) runs a thousand replicates in
# roughly 24 CPU-minutes, a couple of minutes across these cores. Memory is one packed
# copy shared by fork plus one scratch buffer per worker: about 1.1 GB at the deepest
# donor, so 8 GB is already generous.
set -euo pipefail
: "${MANIFEST:?set MANIFEST to manifest_ig.tsv}"
: "${OUT_DIR:?set OUT_DIR for the per-donor cross-check tables}"
REPO="${PRISM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$REPO/experiments/peptide_prism/ig_permutation_null.py" ] || {
  echo "no ig_permutation_null.py under $REPO; set PRISM_REPO to the checkout" >&2; exit 1; }
row=$((SLURM_ARRAY_TASK_ID + 2))
line=$(sed -n "${row}p" "$MANIFEST")
[ -n "$line" ] || { echo "no manifest row $row" >&2; exit 1; }
donor=$(printf '%s' "$line" | cut -f1)
peaks=$(printf '%s' "$line" | cut -f2)
fasta=$(printf '%s' "$line" | cut -f3)
# The search wrote its outputs next to the PEAKS CSV it copied in, so the PSM table is
# derived from the manifest rather than passed separately: a mismatched pair would
# cross-check one donor's peptides against another donor's repertoire.
pep="$(dirname "$peaks")/prism_out${PRISM_OUT_TAG:-_ig}/$(basename "$peaks").pep.csv.gz"
[ -s "$pep" ] || { echo "$donor: no PRISM output at $pep" >&2; exit 1; }
cd "$REPO"
uv run python experiments/peptide_prism/ig_permutation_null.py run \
  --pep "$pep" --ig-fasta "$fasta" --out "$OUT_DIR/$donor.tsv" \
  --replicates "${IG_NULL_REPLICATES:-1000}"
