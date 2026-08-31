#!/bin/bash
#SBATCH --job-name=mp_unipept_tables
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail

# Downloads UniProtKB (SwissProt + TrEMBL, ~109 GB compressed TrEMBL) and parses
# it into the .tsv.lz4 tables sa-builder consumes. Long, I/O- and network-bound,
# not RAM-bound. Needs internet (p.hpcl94c compute nodes have it), gawk, lz4,
# xmllint, pigz, curl, cargo. `pv` is satisfied by the cat shim in $UROOT/bin.
UROOT="${UROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/unipept}"
export PATH="$UROOT/bin:$HOME/.cargo/bin:$PATH:/fs/pool/pool-hartout/.conda/bin"

cd "$UROOT/src/unipept-database"
/usr/bin/time -v bash scripts/generate_sa_tables.sh \
    --database-sources swissprot,trembl \
    --output-dir "$UROOT/tables" \
    --temp-dir "$UROOT/tmp"

ls -lh "$UROOT/tables"/*.tsv.lz4
echo "uniprot version: $(cat "$UROOT/tables/.version" 2>/dev/null || echo unknown)"
