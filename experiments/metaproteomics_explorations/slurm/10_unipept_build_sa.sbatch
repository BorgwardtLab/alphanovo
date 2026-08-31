#!/bin/bash
#SBATCH --job-name=mp_unipept_build_sa
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=1100G
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail

# Builds the sparse suffix array. RAM-bound: the Unipept 6.0 paper cites a
# ">=750 GB machine" for a full k=1 build; k=3 lib-sais native sparse needs less,
# but we request 1200G (node has 2250G) against the verified anchor to avoid OOM.
# /usr/bin/time -v captures the real peak RSS so the next build can be sized down.
UROOT="${UROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/unipept}"
export PATH="$UROOT/bin:$HOME/.cargo/bin:$PATH:/fs/pool/pool-hartout/.conda/bin"

# sa-builder wants a 4-col TSV (accession, taxon_id, sequence, functional_annotations).
# uniprot_entries.tsv has 8 cols: id, accession(2), version, taxon_id(4), type, name, sequence(7), fa(8).
PROTEINS="$UROOT/tmp/proteins.tsv"
if [ ! -s "$PROTEINS" ]; then
    lz4 -dc "$UROOT/tables/uniprot_entries.tsv.lz4" \
        | gawk -F'\t' 'BEGIN{OFS="\t"} {print $2,$4,$7,$8}' > "$PROTEINS"
fi
echo "proteins.tsv rows: $(wc -l < "$PROTEINS")"

/usr/bin/time -v "$UROOT/src/unipept-index/target/release/sa-builder" \
    --database-file "$PROTEINS" \
    --output-sa "$UROOT/index/index.sa" \
    --output-proteins "$UROOT/index/index.proteins.bin" \
    --output-mapping "$UROOT/index/index.mapping" \
    --sparseness-factor 3 \
    --construction-algorithm lib-sais \
    --compress-sa \
    --mapping-style bit-vec

ls -lh "$UROOT/index"/
