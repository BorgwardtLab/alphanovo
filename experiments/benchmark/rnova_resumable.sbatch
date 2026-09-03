#!/bin/bash
#SBATCH --job-name=rnova_resumable
#SBATCH --partition=p.hpcl91,p.hpcl94g
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rnovares_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rnovares_%A_%a.err
#
# Resumable RNoVA runner. Same per-(cell,species) contract and batch_size=1
# guarantee as rerun_rnova_b1.sbatch, but big species are split into fixed-size
# MGF chunks so requeue loses only in-flight chunks. Completed artifacts persist
# on GPFS and are reused only after content/runtime/candidate validation.
#
# Usage: sbatch --array=0-N%K rnova_resumable.sbatch <manifest> [chunk_size]
#   manifest: one "<cell>|<species>" per line.
#   chunk_size: spectra per chunk (default 100000). Species at or below this run
#               whole, exactly as the non-chunked runner did.
set -uo pipefail
export PATH=/fs/home/hartout/.pixi/bin:$PATH
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
cd "$REPO"

MANIFEST="${1:?usage: sbatch ... rnova_resumable.sbatch <manifest> [chunk_size]}"
CHUNK_SIZE="${2:-100000}"
SEQFILL_PROCS="${RNOVA_SEQFILL_PROCS:-8}"
SHARD_COUNT="${RNOVA_CHUNK_SHARD_COUNT:-1}"
SHARD_INDEX="${RNOVA_CHUNK_SHARD_INDEX:-0}"
# SeqFiller processes are CPU-bound; never oversubscribe the allocated cores.
if [[ ! "$SEQFILL_PROCS" =~ ^[1-9][0-9]*$ ]]; then
  echo "FATAL: RNOVA_SEQFILL_PROCS must be a positive integer, got '$SEQFILL_PROCS'" >&2
  exit 1
fi
if (( SEQFILL_PROCS > ${SLURM_CPUS_PER_TASK:-1} )); then
  echo "FATAL: RNOVA_SEQFILL_PROCS ($SEQFILL_PROCS) exceeds --cpus-per-task (${SLURM_CPUS_PER_TASK:-1})" >&2
  exit 1
fi
if [[ ! "$SHARD_COUNT" =~ ^[1-9][0-9]*$ ]] || [[ ! "$SHARD_INDEX" =~ ^[0-9]+$ ]] \
  || [ "$SHARD_INDEX" -ge "$SHARD_COUNT" ]; then
  echo "FATAL: shard index/count must satisfy 0 <= index < count; got $SHARD_INDEX/$SHARD_COUNT" >&2
  exit 1
fi

requeue_before_timeout() {
  echo "USR1: requeueing $SLURM_JOB_ID; completed content-addressed chunks will resume"
  scontrol requeue "$SLURM_JOB_ID" || exit 1
  exit 0
}
trap requeue_before_timeout USR1

# Each (cell,species) shares one pin dir keyed by cell/species. Two array tasks
# on the same species would race on the pinned vocab, so refuse a manifest with
# duplicate lines rather than silently assemble a CSV from mismatched vocab.
if [ "$(sort "$MANIFEST" | uniq -d | grep -c .)" -ne 0 ]; then
  echo "FATAL: manifest has duplicate <cell>|<species> lines; each must be unique:"; sort "$MANIFEST" | uniq -d
  exit 1
fi

line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
cell="${line%%|*}"; sp="${line##*|}"
[ -n "$cell" ] && [ -n "$sp" ] || { echo "FATAL: bad manifest line $SLURM_ARRAY_TASK_ID: '$line'"; exit 1; }

mgf_dir=$(python3 -c "
import yaml
c=yaml.safe_load(open('experiments/benchmark/config/datasets.yaml'))
print(c['root']+'/'+c['cells']['$cell']['mgf_dir'])")
MGF="$mgf_dir/$sp.mgf"

# RNoVA stages whole MGFs and decoys under mktemp. Never inherit the shared login
# TMPDIR that is pruned mid-run; use job-private node-local scratch when it fits,
# otherwise a private benchmark directory. Input size plus 5 GB covers both copies.
SIZE=$(stat -c%s "$MGF")
REQUIRED_GB=$(( SIZE / 1000000000 + 5 ))
REQUIRED_GB="$REQUIRED_GB" BENCH_TMP_FALLBACK="$BENCH/tmp" source "$REPO/experiments/benchmark/select_tmpdir.sh" || exit 1
OUT_DIR="$BENCH/predictions/RNoVA/$cell"
OUT="$OUT_DIR/$sp.csv"
mkdir -p "$OUT_DIR"

WANT=$(grep -c '^BEGIN IONS' "$MGF")
echo "=== RNoVA resumable | $cell / $sp | $(hostname) | spectra=$WANT | chunk_size=$CHUNK_SIZE | shard=$SHARD_INDEX/$SHARD_COUNT ==="

ENV_DIR="$REPO/experiments/benchmark/envs/rnova"
RUNTIME_MANIFEST="$ENV_DIR/runtime_manifest.json"
RESUME_RUNNER="$REPO/experiments/benchmark/rnova_resumable.sbatch"
CHUNK_DIR="$BENCH/predictions/RNoVA/.chunks/$cell/$sp"
PIN_DIR="$CHUNK_DIR/pin"
if [ "$SHARD_COUNT" -eq 1 ]; then
  CHUNK_MGF_DIR="$CHUNK_DIR/mgf"
else
  CHUNK_MGF_DIR="$CHUNK_DIR/mgf/shard_${SHARD_INDEX}_of_${SHARD_COUNT}"
fi
CHUNK_OUT="$CHUNK_DIR/out"
mkdir -p "$PIN_DIR" "$CHUNK_MGF_DIR" "$CHUNK_OUT"
FINALIZATION_MARKER="$CHUNK_DIR/.needs-finalize"

CACHE_CALL() {
  uv run --offline --frozen python -m experiments.benchmark.rnova_cache "$@"
}
CHUNK_CALL() {
  uv run --offline --frozen python -m experiments.benchmark.rnova_chunk "$@"
}

PINNED_CALL() {  # forwards args to run_isolated_pinned.sh inside the pixi env
  pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e rnova bash -lc \
    "bash \"\$PIXI_PROJECT_ROOT/run_isolated_pinned.sh\" $*"
}

if [ "$SHARD_COUNT" -gt 1 ]; then
  for artifact in "$PIN_DIR/candidate.txt" "$PIN_DIR/staged.mgf" "$PIN_DIR/manifest.json"; do
    [ -s "$artifact" ] || {
      echo "FATAL: stage-five sharding requires a complete pre-existing pin cache; missing $artifact" >&2
      exit 1
    }
  done
fi

# Pin the global top-k PTM vocabulary once for every species, including small
# species. Reuse requires an exact content-addressed provenance match.
PINNED_CALL "pin $(printf %q "$MGF") $(printf %q "$PIN_DIR")" \
  || { echo "FAIL $cell/$sp pin (stages 1-4)"; exit 1; }
[ -s "$PIN_DIR/candidate.txt" ] && [ -s "$PIN_DIR/staged.mgf" ] && [ -s "$PIN_DIR/manifest.json" ] \
  || { echo "FAIL $cell/$sp: pin produced incomplete artifacts"; exit 1; }

# Small species run stage 5 once over the pinned, SCANS-injected whole MGF.
# cmd_seqfill itself validates source/runtime/candidate/output hashes before reuse.
if [ "$SHARD_COUNT" -gt 1 ] && [ "$WANT" -le "$CHUNK_SIZE" ]; then
  echo "FATAL: stage-five sharding requires more than one chunk; got $WANT spectra with chunk size $CHUNK_SIZE" >&2
  exit 1
fi

if [ "$WANT" -le "$CHUNK_SIZE" ]; then
  PINNED_CALL "seqfill $(printf %q "$PIN_DIR/staged.mgf") $(printf %q "$OUT") $(printf %q "$PIN_DIR/candidate.txt")" \
    || { echo "FAIL $cell/$sp (whole SeqFiller)"; exit 1; }
  GOT=$(( $(wc -l < "$OUT") - 1 ))
  [ "$GOT" -eq "$WANT" ] || { echo "FAIL $cell/$sp whole output $GOT != $WANT"; exit 1; }
  echo "ok $cell/$sp rows=$GOT"
  exit 0
fi

# Big species split only stage 5. The fixed vocabulary preserves whole-file
# semantics; each chunk cache is accepted by hashes, never by row count alone.
if [ -s "$OUT" ] && [ -s "${OUT}.manifest.json" ] \
  && CACHE_CALL validate-output "$PIN_DIR/staged.mgf" "$OUT" "$RUNTIME_MANIFEST" \
       "$RESUME_RUNNER" "${OUT}.manifest.json" \
       --candidate "$PIN_DIR/candidate.txt" --pin-manifest "$PIN_DIR/manifest.json"; then
  echo "skip: content-validated complete output ($WANT spectra)"
  exit 0
fi

# 2. Split the SCANS-injected staged MGF (NOT raw $MGF) so chunk SCANS match the
#    whole-file run and stage 5 never hits read_mgf's crashing TITLE fallback.
mapfile -t CHUNKS < <(
  uv run python -m experiments.benchmark.rnova_chunk split \
    "$PIN_DIR/staged.mgf" "$CHUNK_MGF_DIR" --chunk-size "$CHUNK_SIZE" \
    --shard-index "$SHARD_INDEX" --shard-count "$SHARD_COUNT"
)
[ "${#CHUNKS[@]}" -gt 0 ] || { echo "FAIL $cell/$sp: split produced no chunks"; exit 1; }
echo "split shard $SHARD_INDEX/$SHARD_COUNT into ${#CHUNKS[@]} chunks"

# 3. Stage 5 per chunk. Independent batch-one processes share one GPU without
# changing any spectrum's decoding inputs, and every output keeps its own
# content-addressed manifest. Useful concurrency follows the allocated cores.
run_chunk() {
  local chunk="$1" ccsv="$2" cbase cwant cgot
  cbase=$(basename "$chunk" .mgf)
  cwant=$(grep -c '^BEGIN IONS' "$chunk")
  PINNED_CALL "seqfill $(printf %q "$chunk") $(printf %q "$ccsv") $(printf %q "$PIN_DIR/candidate.txt")" \
    || { echo "FAIL $cell/$sp chunk $cbase -- resubmit to resume"; return 1; }
  cgot=$(( $(wc -l < "$ccsv" 2>/dev/null || echo 1) - 1 ))
  [ "$cgot" -eq "$cwant" ] \
    || { echo "FAIL $cell/$sp chunk $cbase produced $cgot != $cwant -- resubmit"; return 1; }
}

wait_group() {
  local pid failed=0
  for pid in "${chunk_pids[@]}"; do
    wait "$pid" || failed=1
  done
  chunk_pids=()
  [ "$failed" -eq 0 ]
}

chunk_csvs=()
chunk_pids=()
for chunk in "${CHUNKS[@]}"; do
  cbase=$(basename "$chunk" .mgf)
  ccsv="$CHUNK_OUT/$cbase.csv"
  chunk_csvs+=("$ccsv")
  run_chunk "$chunk" "$ccsv" &
  chunk_pids+=("$!")
  if [ "${#chunk_pids[@]}" -eq "$SEQFILL_PROCS" ]; then
    wait_group || exit 1
  fi
done
wait_group || exit 1
if [ "$SHARD_COUNT" -gt 1 ]; then
  CHUNK_CALL mark-needs-finalization "$FINALIZATION_MARKER" "$cell" "$sp" "$SHARD_COUNT" \
    || { echo "FAIL $cell/$sp: could not record required finalization"; exit 1; }
  echo "ok $cell/$sp shard $SHARD_INDEX/$SHARD_COUNT cached ${#CHUNKS[@]} chunks; finalizer required"
  exit 0
fi


# 4. All chunks complete: assemble in split order and verify the total.
uv run python -m experiments.benchmark.rnova_chunk concat "$OUT" "${chunk_csvs[@]}" \
  || { echo "FAIL $cell/$sp concat"; exit 1; }
CACHE_CALL write-output "$PIN_DIR/staged.mgf" "$OUT" "$RUNTIME_MANIFEST" \
  "$RESUME_RUNNER" "${OUT}.manifest.json" \
  --candidate "$PIN_DIR/candidate.txt" --pin-manifest "$PIN_DIR/manifest.json" \
  || { echo "FAIL $cell/$sp final provenance"; exit 1; }
GOT=$(( $(wc -l < "$OUT") - 1 ))
if [ "$GOT" -eq "$WANT" ]; then
  echo "ok $cell/$sp rows=$GOT (from ${#CHUNKS[@]} chunks)"
  exit 0
fi
echo "FAIL $cell/$sp assembled $GOT != $WANT"; rm -f "$OUT"; exit 1
