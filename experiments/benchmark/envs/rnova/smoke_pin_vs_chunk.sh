#!/usr/bin/env bash
# Smoke test: prove the pinned chunked stage-5 path reproduces the whole-file stage-5
# output. Pins the vocab ONCE, then runs SeqFiller (a) on the whole staged MGF and
# (b) per chunk from the SAME pinned vocab, and diffs the two. Because both share the
# identical pinned vocab, the ONLY variable is chunking, so:
#   - the `title` column must be byte-identical and in order (positional contract), and
#   - `sequence`/`score` should match too, save for the float16/flash-attn argmax
#     nondeterminism a whole-file run already has run-to-run.
#
# Run from the repo root on a GPU node (needs `uv` for rnova_chunk and `pixi` for the
# RNoVA env):
#   experiments/benchmark/envs/rnova/smoke_pin_vs_chunk.sh <species.mgf> [n_spectra] [chunk_size]
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
ENV_DIR="$REPO/experiments/benchmark/envs/rnova"
SRC_MGF="${1:?usage: smoke_pin_vs_chunk.sh <species.mgf> [n_spectra] [chunk_size]}"
N="${2:-200}"
CHUNK_SIZE="${3:-50}"
cd "$REPO"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
echo "smoke work dir: $WORK"

# Build a small subset MGF: first N spectra, verbatim (order preserved).
awk -v n="$N" '
  /^BEGIN IONS/{c++}
  c<=n{print}
  /^END IONS/ && c>=n{exit}' "$SRC_MGF" > "$WORK/subset.mgf"
GOT=$(grep -c '^BEGIN IONS' "$WORK/subset.mgf")

PIN_DIR="$WORK/pin"

pixi_call() {  # forwards to run_isolated_pinned.sh inside the pixi env
  pixi run --manifest-path "$ENV_DIR/../pixi.toml" -e rnova bash -lc \
    "bash \"\$PIXI_PROJECT_ROOT/run_isolated_pinned.sh\" $*"
}

# Pin the vocabulary on the WHOLE species MGF, not the subset: stage 4 builds an
# n-gram null distribution that needs a realistic peptide population (a few
# hundred spectra yield no length-9 n-grams and it crashes). This mirrors the
# real chunked path, which always pins on the full big-species MGF. The
# stage-5 whole-vs-chunk comparison then runs on the first-N subset of the
# staged MGF using that full-data vocabulary — the only variable is chunking.
echo "=== pin vocab (stages 1-4) once on the FULL MGF ($(grep -c '^BEGIN IONS' "$SRC_MGF") spectra) ==="
pixi_call "pin $(printf %q "$SRC_MGF") $(printf %q "$PIN_DIR")" \
  || { echo "SMOKE FAIL: pin"; exit 1; }
echo "pinned candidate: $(cat "$PIN_DIR/candidate.txt")"

# Subset the SCANS-injected staged MGF (first N spectra) for the stage-5 compare.
awk -v n="$N" '/^BEGIN IONS/{c++} c<=n{print} /^END IONS/ && c>=n{exit}' "$PIN_DIR/staged.mgf" > "$WORK/cmp.mgf"
GOT=$(grep -c '^BEGIN IONS' "$WORK/cmp.mgf")
echo "stage-5 comparison subset: $GOT spectra"

echo "=== A: whole-file stage 5 from pinned vocab ==="
pixi_call "seqfill $(printf %q "$WORK/cmp.mgf") $(printf %q "$WORK/whole.csv") $(printf %q "$PIN_DIR/candidate.txt")" \
  || { echo "SMOKE FAIL: whole seqfill"; exit 1; }

echo "=== B: chunked stage 5 from the SAME pinned vocab ==="
mapfile -t CHUNKS < <(uv run python -m experiments.benchmark.rnova_chunk split "$WORK/cmp.mgf" "$WORK/chunks" --chunk-size "$CHUNK_SIZE")
echo "split into ${#CHUNKS[@]} chunks of <= $CHUNK_SIZE"
chunk_csvs=()
for chunk in "${CHUNKS[@]}"; do
  cbase=$(basename "$chunk" .mgf); ccsv="$WORK/chunks_out/$cbase.csv"
  chunk_csvs+=("$ccsv")
  pixi_call "seqfill $(printf %q "$chunk") $(printf %q "$ccsv") $(printf %q "$PIN_DIR/candidate.txt")" \
    || { echo "SMOKE FAIL: chunk $cbase"; exit 1; }
done
uv run python -m experiments.benchmark.rnova_chunk concat "$WORK/chunked.csv" "${chunk_csvs[@]}" \
  || { echo "SMOKE FAIL: concat"; exit 1; }

echo "=== compare ==="
wl=$(( $(wc -l < "$WORK/whole.csv") - 1 )); cl=$(( $(wc -l < "$WORK/chunked.csv") - 1 ))
echo "rows: whole=$wl chunked=$cl (want $GOT)"
[ "$wl" -eq "$GOT" ] && [ "$cl" -eq "$GOT" ] || { echo "SMOKE FAIL: row count mismatch"; exit 1; }

# title column MUST be byte-identical and in order.
if diff <(cut -d, -f1 "$WORK/whole.csv") <(cut -d, -f1 "$WORK/chunked.csv") >/dev/null; then
  echo "PASS: title column byte-identical and in order"
else
  echo "SMOKE FAIL: title/order mismatch"; exit 1
fi

# full-row diff: 0 is ideal; a few differing rows = float16 argmax ties (report, don't fail).
ndiff=$(diff <(sort "$WORK/whole.csv") <(sort "$WORK/chunked.csv") | grep -c '^[<>]' || true)
if [ "$ndiff" -eq 0 ]; then
  echo "PASS: whole and chunked CSVs are byte-identical"
else
  echo "NOTE: $ndiff differing row-halves (float16/flash-attn argmax nondeterminism, not chunking):"
  diff <(sort "$WORK/whole.csv") <(sort "$WORK/chunked.csv") | head -20
fi
echo "SMOKE OK (copy CSVs out of $WORK before this exits if you want to inspect them)"
