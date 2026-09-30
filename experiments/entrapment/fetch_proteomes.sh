#!/bin/bash
# Download the eleven cross-species reference proteomes from UniProt by proteome accession.
# Usage: fetch_proteomes.sh <output-dir>
set -euo pipefail

OUT=${1:?usage: fetch_proteomes.sh <output-dir>}
mkdir -p "$OUT"
TMP_DIR=$(mktemp -d "$OUT/.fetch-proteomes.XXXXXX")
trap 'rm -rf "$TMP_DIR"' EXIT

declare -A UP=(
  [D_radiodurans]=UP000002524
  [D_rerio]=UP000000437
  [Drosophila]=UP000000803
  [E_coli]=UP000000625
  [G_gallus]=UP000000539
  [G_max]=UP000008827
  [G_tundricola]=UP000000343
  [Halobacterium_sp]=UP000000554
  [O_cuniculus]=UP000001811
  [P_tricornutum]=UP000000759
  [T_litoralis]=UP000015502
)

for species in "${!UP[@]}"; do
  accession=${UP[$species]}
  target="$OUT/${species}_${accession}.fasta"
  if [ -s "$target" ] && grep -q '^>' "$target"; then
    echo "have    $species ($accession)"
    continue
  fi
  temporary="$TMP_DIR/${species}_${accession}.fasta"
  curl --fail --retry 3 -sS --max-time 600 -G "https://rest.uniprot.org/uniprotkb/stream" \
    --data-urlencode "query=proteome:${accession}" \
    --data-urlencode "format=fasta" -o "$temporary"
  records=$(grep -c '^>' "$temporary" || true)
  if [ "$records" -eq 0 ]; then
    echo "download for $species ($accession) contains no FASTA records" >&2
    exit 1
  fi
  mv "$temporary" "$target"
  echo "fetched $species ($accession): $records records"
done

echo "Record counts change as UniProt releases; compare against proteomes.tsv."
