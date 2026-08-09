#!/bin/bash
# Plasma Peptide-PRISM run that also searches each donor's own antibody repertoire.
# One task per donor; every task passes THAT donor's repertoire FASTA to -extra, the
# same way run_prism_paired.sbatch passes that donor's VCF to -var. Reads a manifest
# with columns: donor, peaks_csv, ig_fasta.
# Build the manifest and submit:
#   uv run python experiments/peptide_prism/airr_to_fasta.py build-cohort \
#     --igblast-dir "$PRISM_IGBLAST_DIR" --out-dir "$IG_FASTA_DIR"
#   uv run python experiments/peptide_prism/airr_to_fasta.py pair \
#     --peaks-manifest "$PEAKS_DIR/plasma_lab/manifest.tsv" \
#     --fasta-manifest "$IG_FASTA_DIR/ig_fasta_manifest.tsv" \
#     --out "$IG_FASTA_DIR/manifest_ig.tsv"
#   MANIFEST=$IG_FASTA_DIR/manifest_ig.tsv PRISM_CAT="$PLASMA_IG_CAT" \
#     sbatch --array=0-17 experiments/peptide_prism/run_prism_ig.sbatch
#SBATCH --job-name=prism_ig
#SBATCH --partition=p.hpcl94c,p.hpcl93
#SBATCH --cpus-per-task=16
#SBATCH --mem=36G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs/prismig_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs/prismig_%A_%a.err
# Sized from measurement, not habit. A plasma donor peaked at 16.3 GB RSS and finished in
# 7m48s wall on 16 cores, burning 1h22m of CPU: 10.5 cores busy on average, so the search
# scales but the FDR and annotate tail is serial and more cores would not pay. Memory and
# walltime are set at roughly twice and eight times what a donor actually used, which is
# headroom for the deepest repertoire without idling three quarters of a node.
set -euo pipefail
: "${MANIFEST:?set MANIFEST to manifest_ig.tsv}"
: "${PRISM_CAT:?set PRISM_CAT (use PLASMA_IG_CAT; it must name Extra)}"
REPO="${PRISM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
[ -x "$REPO/experiments/peptide_prism/run_prism.sh" ] || {
  echo "no run_prism.sh under $REPO; set PRISM_REPO to the checkout" >&2; exit 1; }
mkdir -p /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs
row=$((SLURM_ARRAY_TASK_ID + 2))
line=$(sed -n "${row}p" "$MANIFEST")
[ -n "$line" ] || { echo "no manifest row $row" >&2; exit 1; }
donor=$(printf '%s' "$line" | cut -f1)
peaks=$(printf '%s' "$line" | cut -f2)
fasta=$(printf '%s' "$line" | cut -f3)
# A missing repertoire is not a reference-only run: the point of this pass is the IG
# track, and a silently genome-only donor would be pooled with the rest as if it had
# been searched. Fail the task instead.
[ -s "$fasta" ] || { echo "$donor: empty or missing repertoire FASTA $fasta" >&2; exit 1; }
out="$(dirname "$peaks")/prism_out${PRISM_OUT_TAG:-_ig}"
# 28G of heap against 36G of cgroup: the measured peak was 16.3 GB, and leaving the JVM
# room above that keeps the collector from thrashing without reserving a whole node.
export PRISM_XMX="${PRISM_XMX:-28G}"
echo "$donor: -extra $fasta"
bash "$REPO/experiments/peptide_prism/run_prism.sh" "$peaks" "$out" "$PRISM_CAT" \
  -maxlen 25 -nthreads "$SLURM_CPUS_PER_TASK" -extra "$fasta"
