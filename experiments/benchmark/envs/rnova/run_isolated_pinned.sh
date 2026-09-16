#!/usr/bin/env bash
# Pin-vocab runner for RNoVA: makes the big-species run resumable WITHOUT changing
# any per-spectrum output.
#
# RNovA.sh runs a 6-stage directory pipeline. Stages 1-4 (decoy gen -> PathSearcher
# -> FDR1 -> workflow.py clustering) compute a GLOBAL top-k PTM vocabulary from the
# whole input set, and that vocabulary is the candidate set fed to stage 5 (SeqFiller).
# Running the full pipeline per chunk therefore recomputes the vocab from each chunk's
# spectra and is NOT output-identical to a whole-file run. But stage 5 itself is
# per-spectrum (batch_size=1, no BatchNorm, spectra read independently) and its only
# cross-spectrum input is that single vocab string. So the safe recipe is:
#
#   1. `pin`     : run stages 1-4 ONCE on the whole species MGF to fix the vocab.
#   2. `seqfill` : run stage 5 per chunk with that FIXED vocab -> each spectrum's row
#                  is identical to a whole-file run (modulo the same float16/flash-attn
#                  nondeterminism two whole-file runs already have).
#   3. `whole`   : pin + seqfill on the whole MGF -- the non-chunked fallback and a way
#                  to reproduce the whole-file target CSV from a pinned vocab.
#
# The benchmark matches predictions to ground truth POSITIONALLY (row order), so every
# path here preserves MGF spectrum order end-to-end. SCANS= is injected on the WHOLE
# MGF before splitting, so each chunk carries the same global SCANS the whole-file run
# would assign; the decoy MGFs are only needed by stages 1-4 (target-vs-decoy FDR) and
# are dropped from the per-chunk stage-5 runs, whose only consumed output is the target
# CSV.
#
# Usage:
#   run_isolated_pinned.sh pin     <species.mgf> <pin_dir>
#   run_isolated_pinned.sh seqfill <chunk.mgf>   <out.csv> <candidate_file>
#   run_isolated_pinned.sh whole   <species.mgf> <out.csv> [pin_dir]
set -uo pipefail

ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RNOVA_DIR="$ENV_DIR/RNovA"
SEQFILLER_DIR="$RNOVA_DIR/RNovA_SeqFiller_Inference"
CFG="$SEQFILLER_DIR/configs/train/train.yaml"
REPO_ROOT="$(cd "$ENV_DIR/../../../.." && pwd)"
RUNTIME_MANIFEST="$ENV_DIR/runtime_manifest.json"
RUNNER="$ENV_DIR/run_isolated_pinned.sh"
# The fixed 19-token prefix RNovA.sh prepends to the stage-4 top-k list (RNovA.sh:63).
CANDIDATE_PREFIX="A;C|UniMod:4;D;E;F;G;H;K;L;M;N;P;Q;R;S;T;V;W;Y"
# Stage 4 defines SeqFiller's complete PTM vocabulary, so these settings are
# constants and their resulting candidate string is hashed into every artifact.
# UniMod naming cannot express most benchmark modifications in SeqFiller's
# fixed formula table. Increasing top-k admits artifact tokens, reduces
# parseability, and does not recover the held-out modification. Measurements
# and rejected alternatives are recorded in PROVENANCE.md.
USE_UNIMOD=false
TOPK_PTM=3
# Environment.__init__ (SeqFiller data/environment_greedy.py:53-56) builds its knapsack
# matrix under `if n <= 32 ... elif 32 < n <= 64`, with NO else branch: past 64 candidates
# self.knapsack_matrix is never assigned and decoding dies later with an unrelated
# AttributeError. The 19-token prefix leaves 45 slots. Fail here instead.
MAX_CANDIDATES=64

die() { echo "FATAL: $*" >&2; exit 1; }
cache() {
  uv run --offline --frozen --project "$REPO_ROOT" \
    python -m experiments.benchmark.rnova_cache "$@"
}

check_runtime() {
  [ -s "$RUNTIME_MANIFEST" ] || die "runtime manifest missing: $RUNTIME_MANIFEST; rerun setup.sh"
  cache validate-runtime "$ENV_DIR" "$RUNTIME_MANIFEST" || die "runtime differs from $RUNTIME_MANIFEST"
}


# Single EXIT trap that cleans every node-local scratch dir this process created, so
# chaining pin+seqfill (whole mode) in one process does not leak or clobber traps.
_CLEANUP_DIRS=()
_cleanup() {
  local d
  for d in "${_CLEANUP_DIRS[@]:-}"; do [ -n "$d" ] && rm -rf "$d"; done
}
trap _cleanup EXIT
mktemp_tracked() {  # <destination_variable>; call directly so registration stays in this shell
  local d
  d="$(mktemp -d)" || die "mktemp failed"
  _CLEANUP_DIRS+=("$d")
  printf -v "$1" '%s' "$d"
}

# Inject a SCANS=<index> line for every spectrum that lacks one, numbering spectra by
# file order (the metaptcm MGFs carry neither SCANS nor a dotted TITLE, so read_mgf's
# fallback crashes without this). Idempotent: spectra that already have SCANS pass
# through unchanged. Whole-file and chunked paths use these same assigned SCANS.
inject_scans() {  # <src_mgf> <dst_mgf>
  awk 'BEGIN{n=0}
       /^BEGIN IONS/{n++; s=0; print; next}
       /^SCANS=/{s=1; print; next}
       /^END IONS/{if(!s) print "SCANS=" n; print; next}
       {print}' "$1" > "$2" || die "SCANS injection failed for $1"
}

# The SeqFiller config is a vendored, gitignored artifact that can silently drift back
# to batch_size: 128; batching alters ~22% of decode calls, so refuse anything else.
check_bs1() {
  grep -q '^batch_size: 1$' "$CFG" \
    || die "$CFG must be 'batch_size: 1', got: $(grep '^batch_size:' "$CFG" || echo MISSING)"
}

# Run stages 1-4 on the whole MGF once and persist the pinned candidate vocab.
# The cache is reused only when the source, full runtime manifest, runner,
# staged MGF, and candidate vocabulary hashes all match.
cmd_pin() {  # <species.mgf> <pin_dir>
  local mgf="$1" pin_dir="$2"
  [ -f "$mgf" ] || die "input MGF not found: $mgf"
  check_runtime
  mkdir -p "$pin_dir" || die "cannot create pin_dir $pin_dir"
  local staged="$pin_dir/staged.mgf"
  local cand="$pin_dir/candidate.txt"
  local manifest="$pin_dir/manifest.json"

  if [ -s "$cand" ] && [ -s "$staged" ] && [ -s "$manifest" ]; then
    if cache validate-pin "$mgf" "$staged" "$cand" "$RUNTIME_MANIFEST" "$RUNNER" "$manifest"; then
      echo "pin: reuse content-validated vocab + staged MGF in $pin_dir"
      return 0
    fi
    die "stale or corrupt pin cache in $pin_dir; relocate it before retrying"
  fi
  if [ -e "$cand" ] || [ -e "$staged" ] || [ -e "$manifest" ]; then
    die "partial pin cache in $pin_dir; relocate it before retrying"
  fi

  # Publish the SCANS-injected whole MGF atomically; chunks are split from this so
  # each carries the same global SCANS the whole-file run would assign.
  local staged_tmp="$pin_dir/.staged.mgf.partial.$$"
  inject_scans "$mgf" "$staged_tmp"
  mv -f "$staged_tmp" "$staged" || { rm -f "$staged_tmp"; die "cannot publish staged MGF"; }

  local work; mktemp_tracked work
  local in_dir="$work/in"
  local decoy_dir="$in_dir/decoy_mgf"
  mkdir -p "$decoy_dir" || die "cannot create work dirs"
  cp "$staged" "$in_dir/staged.mgf" || die "cannot stage MGF into work dir"

  # Stages 1-4 reproduced from RNovA.sh at the documented upstream settings.
  echo "pin step 1/4: decoy generation"
  ( cd "$RNOVA_DIR" && python decoy_spectrum_generator.py "$in_dir" "$decoy_dir" ) \
    || die "stage 1 (decoy_spectrum_generator.py) failed"
  echo "pin step 2/4: PathSearcher inference"
  ( cd "$RNOVA_DIR/RNovA_PathSearcher_Inference" \
      && python Inference_Node.py "$in_dir"/*.mgf "$decoy_dir"/*.mgf ) \
    || die "stage 2 (Inference_Node.py) failed"
  echo "pin step 3/4: FDR stage 1"
  ( cd "$RNOVA_DIR" && python FDR_stage1.py "$in_dir" "$decoy_dir" ) \
    || die "stage 3 (FDR_stage1.py) failed"

  echo "pin step 4/4: clustering + top-k PTM vocabulary"
  local topk_ptm rc
  local filtered="$in_dir/staged_rnova_denovo_path_node_path001fdr.csv"
  [ -f "$filtered" ] || die "stage 3 produced no filtered path CSV: $filtered"
  if [ "$(wc -l < "$filtered")" -le 1 ]; then
    echo "pin: no paths satisfy 1% FDR; using base-residue vocabulary"
    topk_ptm=""
    printf 'filled_sequence\n' > "$in_dir/filled_peptides.csv" || die "cannot record empty discovery"
  else
    set -o pipefail
    local workflow_args=(--topk-ptm "$TOPK_PTM")
    [ "$USE_UNIMOD" = true ] && workflow_args=(--use-unimod --topk-ptm "$TOPK_PTM")
    topk_ptm=$( cd "$RNOVA_DIR" \
        && python workflow.py "$filtered" "${workflow_args[@]}" \
           | tee /dev/stderr \
           | awk -F': ' '/^topk_ptm_annotation: /{print $2}' )
    rc=$?
    [ "$rc" -eq 0 ] || die "stage 4 (workflow.py) failed (rc=$rc)"
  fi

  # Known named residues are omitted by upstream's numeric top-k extraction.
  # Preserve that numeric list, but retain named residues already found in discovery.
  cp "$in_dir/filled_peptides.csv" "$pin_dir/filled_peptides.csv" || die "cannot preserve filled discovery"
  local cand_tmp="$pin_dir/.candidate.txt.partial.$$"
  uv run --offline --frozen --project "$REPO_ROOT" \
    python -m experiments.benchmark.rnova_candidates \
    "${CANDIDATE_PREFIX};${topk_ptm}" "$pin_dir/filled_peptides.csv" \
    "$SEQFILLER_DIR/utils/AA_PTM_Mol_Formula" "$cand_tmp" "$pin_dir/candidate_evidence.json" \
    || die "candidate retention failed"
  mv -f "$cand_tmp" "$cand" || { rm -f "$cand_tmp"; die "cannot publish candidate file"; }
  cache write-pin "$mgf" "$staged" "$cand" "$RUNTIME_MANIFEST" "$RUNNER" "$manifest" \
    || die "cannot write pin provenance manifest"
  echo "pin: topk_ptm=${topk_ptm}"
  echo "pin: candidate vocab -> $cand"
}

# Run stage 5 (SeqFiller) on ONE MGF with the pinned vocab and publish atomically.
# No decoys: a target MGF's rows depend only on its own spectra + the vocab string.
cmd_seqfill() {  # <chunk.mgf> <out.csv> <candidate_file>
  local chunk="$1" out="$2" cand_file="$3"
  [ -f "$chunk" ] || die "chunk MGF not found: $chunk"
  [ -s "$cand_file" ] || die "candidate vocab file missing/empty: $cand_file"
  check_runtime
  check_bs1
  local pin_manifest; pin_manifest="$(dirname "$cand_file")/manifest.json"
  [ -s "$pin_manifest" ] || die "pin provenance manifest missing: $pin_manifest"
  local out_manifest="${out}.manifest.json"
  if [ -s "$out" ] && [ -s "$out_manifest" ]; then
    if cache validate-output "$chunk" "$out" "$RUNTIME_MANIFEST" "$RUNNER" "$out_manifest" \
        --candidate "$cand_file" --pin-manifest "$pin_manifest"; then
      echo "seqfill: reuse content-validated $out"
      return 0
    fi
    echo "seqfill: stale or corrupt cache; regenerating $out"
  fi
  local cand; cand="$(cat "$cand_file")"   # strips trailing newline, keeps trailing ';'
  [ -n "$cand" ] || die "empty candidate string in $cand_file"
  local n_cand; n_cand=$(printf '%s' "$cand" | tr ';' '\n' | grep -c .)
  [ "$n_cand" -le "$MAX_CANDIDATES" ] \
    || die "candidate vocabulary has $n_cand entries, over SeqFiller's knapsack ceiling of $MAX_CANDIDATES; lower TOPK_PTM"
  local work; mktemp_tracked work
  local stem; stem="$(basename "$chunk" .mgf)"
  cp "$chunk" "$work/$stem.mgf" || die "cannot stage chunk"

  # Inference_Sequence.py loads configs/ and save/rnova.pt relative to its own dir and
  # writes <mgf>[:-4]_rnova_denovo_seq.csv next to the input, so run from SEQFILLER_DIR
  # on the node-local copy.
  ( cd "$SEQFILLER_DIR" && python Inference_Sequence.py "$work/$stem.mgf" "$cand" ) \
    || die "stage 5 (Inference_Sequence.py) failed for $chunk"
  local produced="$work/${stem}_rnova_denovo_seq.csv"
  [ -f "$produced" ] || die "SeqFiller produced no output: $produced"

  # Atomic publish: node-local -> GPFS is cross-FS, so stream into a sibling .partial
  # on the destination filesystem, then rename(2). $out is only ever absent or complete.
  local out_dir; out_dir="$(dirname "$out")"
  mkdir -p "$out_dir" || die "cannot create out dir $out_dir"
  local tmp_out="$out_dir/.$(basename "$out").partial.$$"
  cp "$produced" "$tmp_out" && mv -f "$tmp_out" "$out" || { rm -f "$tmp_out"; die "cannot publish $out"; }
  rm -f "$tmp_out"
  echo "seqfill: wrote $out ($(( $(wc -l < "$out") - 1 )) rows)"
  cache write-output "$chunk" "$out" "$RUNTIME_MANIFEST" "$RUNNER" "$out_manifest" \
    --candidate "$cand_file" --pin-manifest "$pin_manifest" \
    || die "cannot write output provenance manifest for $out"
}

# Non-chunked fallback: pin the vocab then seqfill the whole staged MGF.
cmd_whole() {  # <species.mgf> <out.csv> [pin_dir]
  local mgf="$1" out="$2" pin_dir="${3:-}"
  if [ -z "$pin_dir" ]; then
    mktemp_tracked pin_dir
  fi
  cmd_pin "$mgf" "$pin_dir"
  cmd_seqfill "$pin_dir/staged.mgf" "$out" "$pin_dir/candidate.txt"
}

usage() {
  sed -n '2,32p' "${BASH_SOURCE[0]}" >&2
  exit 1
}

mode="${1:-}"
[ -n "$mode" ] || usage
shift
case "$mode" in
  pin)     [ $# -eq 2 ] || usage; cmd_pin "$@" ;;
  seqfill) [ $# -eq 3 ] || usage; cmd_seqfill "$@" ;;
  whole)   [ $# -ge 2 ] && [ $# -le 3 ] || usage; cmd_whole "$@" ;;
  *)       usage ;;
esac
