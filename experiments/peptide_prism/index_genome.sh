#!/usr/bin/env bash
# Build the GEDI genome index for GRCh38 + Ensembl-110. Run ONCE on a login node
# (downloads genome + annotation from Ensembl). Large artifacts go into GENOME_DIR
# (the user's scratch, NOT the repo and NOT pool-mann-projects). The named index
# "h.ens110" is then referenced by `gedi -e Prism -g h.ens110`; the .oml registry
# entry lands in ~/.gedi/genomic/.
set -euo pipefail
BIN=/fs/pool/pool-hartout/alphanovo/tools/bin
GENOME_DIR="${PRISM_GENOME_DIR:-/fs/pool/pool-hartout/alphanovo/tools/genome}"
mkdir -p "$GENOME_DIR"
cd "$GENOME_DIR"
"$BIN/gedi" -mem 40G -e IndexGenome \
  -organism homo_sapiens -version 110 -n h.ens110 \
  -p -nostar -nobowtie -nokallisto -f "$GENOME_DIR"
