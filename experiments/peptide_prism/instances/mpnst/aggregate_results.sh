#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/config.sh"
cd "$PRISM_REPO"

exec uv run --frozen python -m alphanovo.cli.peptide_prism aggregate \
  --prism-output "$PRISM_RESULTS_DIR" \
  --output-tsv "$PRISM_PEPTIDES_TSV" \
  --annotation-priority "$PRISM_CATEGORIES" \
  --q "$PRISM_Q"
