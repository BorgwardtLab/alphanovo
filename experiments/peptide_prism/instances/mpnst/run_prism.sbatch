#!/bin/bash
# SLURM array for the MPNST manifest. The current conversion yields eight rows,
# so submit with --array=0-7 and adjust the bound if that count changes.
#SBATCH --job-name=prism-mpnst
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=08:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs/prism_mpnst_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs/prism_mpnst_%A_%a.err
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/config.sh"
manifest="${MANIFEST:-$PRISM_MANIFEST}"
runner="$PRISM_REPO/scripts/peptide_prism/run_prism.sh"
if [[ ! -x "$runner" ]]; then
  echo "no generic Peptide-PRISM runner at $runner" >&2
  exit 1
fi
if [[ ! -f "$manifest" ]]; then
  echo "manifest does not exist: $manifest" >&2
  exit 1
fi

if ! type module >/dev/null 2>&1; then
  source /etc/profile.d/modules.sh 2>/dev/null \
    || source /mpcdf/soft/SLE_15/packages/x86_64/Modules/5.4.0/init/bash
fi
command -v java >/dev/null 2>&1 || module load "$PRISM_JAVA_MODULE"
command -v Rscript >/dev/null 2>&1 || module load "$PRISM_R_MODULE"
mkdir -p "$PRISM_LOG_DIR"

# The manifest header is row one; array task zero consumes row two.
row=$((SLURM_ARRAY_TASK_ID + 2))
peaks="$(sed -n "${row}p" "$manifest" | cut -f2)"
if [[ -z "$peaks" ]]; then
  echo "no peaks_csv at manifest row $row" >&2
  exit 1
fi

output_dir="${PRISM_RESULTS_DIR}${PRISM_OUT_TAG:-}"
extra=()
if [[ -n "${PRISM_TEST:-}" ]]; then
  extra=(-test)
fi
bash "$runner" "$peaks" "$output_dir" \
  -nthreads "$SLURM_CPUS_PER_TASK" "${extra[@]}"
