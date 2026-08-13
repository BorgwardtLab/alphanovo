#!/usr/bin/env bash
# Run Peptide-PRISM on one PEAKS-formatted identification CSV. The CSV may come
# from any tool, but it must already use Peptide-PRISM's PEAKS-compatible input
# schema. Analysis choices and executable paths are required environment
# variables so this runner cannot silently select a cohort.
#
# Usage: run_prism.sh <peaks-formatted.csv> <output-dir> [extra Prism arguments...]
set -euo pipefail

if (( $# < 2 )); then
  echo "usage: run_prism.sh <peaks-formatted.csv> <output-dir> [extra Prism arguments...]" >&2
  exit 2
fi

required=(
  PRISM_GEDI
  PRISM_GENOME
  PRISM_XMX
  PRISM_CATEGORIES
  PRISM_MIN_LENGTH
  PRISM_MAX_LENGTH
  PRISM_RLIB
)
for variable in "${required[@]}"; do
  if [[ -z "${!variable:-}" ]]; then
    echo "required environment variable is unset: $variable" >&2
    exit 2
  fi
done

command -v "$PRISM_GEDI" >/dev/null 2>&1 || {
  echo "Peptide-PRISM launcher is not executable: $PRISM_GEDI" >&2
  exit 1
}
command -v java >/dev/null 2>&1 || {
  echo "java not available; configure the analysis instance environment" >&2
  exit 1
}
command -v Rscript >/dev/null 2>&1 || {
  echo "Rscript not available; Peptide-PRISM's FDR step cannot run" >&2
  exit 1
}

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
patch="${PRISM_FDR_PATCH:-$here/fdr_patch}"
if [[ ! -f "$patch/resources/nonparametric_fit.R" ]]; then
  echo "missing FDR patch: $patch/resources/nonparametric_fit.R" >&2
  exit 1
fi
export GEDI_CP_PREPEND="$patch${GEDI_CP_PREPEND:+:$GEDI_CP_PREPEND}"
export R_LIBS_USER="$PRISM_RLIB"

input=$1
output_dir=$2
shift 2
if [[ ! -f "$input" ]]; then
  echo "PEAKS-formatted input CSV does not exist: $input" >&2
  exit 1
fi
mkdir -p "$output_dir"
cp "$input" "$output_dir/"
local_input="$output_dir/$(basename "$input")"

# Region-level progress adds about 1.6 MB per acquisition and obscures array logs.
progress=()
if [[ -n "${PRISM_PROGRESS:-}" ]]; then
  progress=(-progress)
fi

"$PRISM_GEDI" -mem "$PRISM_XMX" -e Prism \
  -g "$PRISM_GENOME" \
  -in "$local_input" \
  -cat "$PRISM_CATEGORIES" \
  -minlen "$PRISM_MIN_LENGTH" \
  -maxlen "$PRISM_MAX_LENGTH" \
  -unidentified -deltaNextStats -D "${progress[@]}" "$@"
