#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/config.sh"
cd "$PRISM_REPO"

exec uv run --frozen python -m alphanovo.cli.peptide_prism convert-cohort \
  --predictions-dir "$PRISM_PREDICTIONS_DIR" \
  --output-dir "$PRISM_PEAKS_DIR" \
  --cohort "$PRISM_COHORT" \
  --min-length "$PRISM_MIN_LENGTH" \
  --max-length "$PRISM_MAX_LENGTH" \
  --p-low "$PRISM_P_LOW" \
  --p-high "$PRISM_P_HIGH"
