#!/usr/bin/env bash
# Build the GRCh38/Ensembl-110 index used by the MPNST instance. Run once on a
# login node; GEDI downloads the reference and registers the named genome.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/config.sh"
if ! type module >/dev/null 2>&1; then
  source /etc/profile.d/modules.sh 2>/dev/null \
    || source /mpcdf/soft/SLE_15/packages/x86_64/Modules/5.4.0/init/bash
fi
command -v java >/dev/null 2>&1 || module load "$PRISM_JAVA_MODULE"
command -v "$PRISM_GEDI" >/dev/null 2>&1 || {
  echo "GEDI launcher is not executable: $PRISM_GEDI" >&2
  exit 1
}

mkdir -p "$PRISM_GENOME_DIR"
cd "$PRISM_GENOME_DIR"
"$PRISM_GEDI" -mem 40G -e IndexGenome \
  -organism homo_sapiens -version 110 -n "$PRISM_GENOME" \
  -p -nostar -nobowtie -nokallisto -f "$PRISM_GENOME_DIR"
