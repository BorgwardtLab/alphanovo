#!/usr/bin/env bash
# Per-species isolation wrapper for RNoVA.
#
# RNovA.sh takes a DIRECTORY, creates <in_dir>/decoy_mgf inside it, and runs its
# decoy generation + PathSearcher + 6-stage FDR over EVERY *.mgf in that directory.
# The benchmark's per-(model,species) contract passes the source MGF dir, which (a)
# is read-only and (b) contains all species — so RNovA processes the whole cell at
# once (tens of millions of peaks) and crashes trying to write decoys into a
# read-only dir. This wrapper stages the single requested species MGF into a fresh
# writable temp dir and runs RNovA.sh there, so it processes exactly one species and
# writes its intermediates in a writable location. Output is copied to $OUT.
#
# Usage: run_isolated.sh <species.mgf> <output.csv>
set -uo pipefail
MGF="$1"; OUT="$2"
ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
stem="$(basename "$MGF" .mgf)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
# RNoVA's PathSearcher (Inference_Node.py) requires a per-spectrum `SCANS=` line and
# otherwise falls back to splitting the TITLE on dots — the metaptcm five-species MGFs
# have neither (TITLE=Index=0,SourceFile=... and no SCANS), causing UnboundLocalError
# 'scan' / IndexError. Inject a SCANS=<index> line where missing (idempotent: MGFs that
# already carry SCANS, e.g. the nine-species set, are passed through unchanged).
awk 'BEGIN{n=0}
     /^BEGIN IONS/{n++; s=0; print; next}
     /^SCANS=/{s=1; print; next}
     /^END IONS/{if(!s) print "SCANS=" n; print; next}
     {print}' "$MGF" > "$work/${stem}.mgf"
# The SeqFiller config is a vendored, gitignored artifact, so setup.sh's `batch_size: 1`
# can silently drift back -- it had: the tree read 128 while only a partial rerun used 1.
# Batching alters ~22% of decode calls and degrades mod-aware peptide metrics, so refuse to
# produce results at any other width rather than emit silently non-comparable numbers.
CFG="$ENV_DIR/RNovA/RNovA_SeqFiller_Inference/configs/train/train.yaml"
grep -q '^batch_size: 1$' "$CFG" \
  || { echo "FATAL: $CFG must be 'batch_size: 1', got: $(grep '^batch_size:' "$CFG")"; exit 1; }
( cd "$ENV_DIR/RNovA" && ./RNovA.sh "$work" false 3 )
rc=$?
if [[ $rc -eq 0 ]]; then
  # Publish atomically. $work is node-local (/tmp) while $OUT is GPFS, so a direct copy is a
  # cross-filesystem stream: an interrupt mid-copy leaves a truncated CSV that a resume would
  # mistake for a finished species. Stage into the destination directory (same filesystem),
  # then rename -- rename(2) is atomic there, so $OUT is either absent or complete.
  tmp_out="$(dirname "$OUT")/.$(basename "$OUT").partial.$$"
  cp "$work/${stem}_rnova_denovo_seq.csv" "$tmp_out" && mv -f "$tmp_out" "$OUT"
  rc=$?
  rm -f "$tmp_out"
fi
exit $rc
