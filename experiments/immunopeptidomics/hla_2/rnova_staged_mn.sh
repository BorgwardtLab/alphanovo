#!/usr/bin/env bash
# Multi-node SeqFiller for RNovA: same as rnova_staged.sh but Step 5 only processes the global file
# subset assigned to this job ((global_idx % N_JOBS) == JOB_IDX), so several 4-GPU jobs on different
# nodes can split one dataset's files with no collision (batch=1 is mandatory -- batching changes the
# RNovA decode output, verified). cand (Step 4 -> Step 5) read from $in_dir/_cand.txt. Run with
# FROM_STAGE=5 TO_STAGE=5 and N_JOBS / JOB_IDX set; other stages behave like rnova_staged.sh.
set -euo pipefail

in_dir="$1"; useunimod="$2"; k="$3"; NGPU="${4:-4}"
FROM=${FROM_STAGE:-1}; TO=${TO_STAGE:-6}
NJOBS=${N_JOBS:-1}; JIDX=${JOB_IDX:-0}
on(){ [ "$FROM" -le "$1" ] && [ "$TO" -ge "$1" ]; }
RNOVA=/fs/pool/pool-hartout/tools/RNovA
decoy_dir="$in_dir/decoy_mgf"; mkdir -p "$decoy_dir"
cd "$RNOVA"

wait_all() {
  local rc=0
  for p in "$@"; do wait "$p" || rc=1; done
  [ "$rc" -eq 0 ] || { echo "ERROR: a sharded process failed" >&2; exit 1; }
}

mapfile -t ALL < <(ls "$in_dir"/*.mgf "$decoy_dir"/*.mgf)
echo "total mgfs: ${#ALL[@]} | this job: N_JOBS=$NJOBS JOB_IDX=$JIDX ngpu=$NGPU"

if on 5; then
  echo "Step 5/6: SeqFiller (multi-node subset, resumable) $(date +%T)"
  cand=$(cat "$in_dir/_cand.txt" 2>/dev/null || echo "A;C|UniMod:4;D;E;F;G;H;K;L;M;N;P;Q;R;S;T;V;W;Y")
  # global file subset for this node
  SUBSET=()
  for ((i=0; i<${#ALL[@]}; i++)); do [ $((i % NJOBS)) -eq "$JIDX" ] && SUBSET+=("${ALL[$i]}"); done
  echo "  this node handles ${#SUBSET[@]} of ${#ALL[@]} files"
  pushd RNovA_SeqFiller_Inference >/dev/null
  pids=()
  for ((g=0; g<NGPU; g++)); do
    shard=()
    for ((i=g; i<${#SUBSET[@]}; i+=NGPU)); do
      f="${SUBSET[$i]}"; [ -s "${f%.mgf}_rnova_denovo_seq.csv" ] || shard+=("$f")
    done
    [ ${#shard[@]} -eq 0 ] && continue
    CUDA_VISIBLE_DEVICES=$g python Inference_Sequence.py "${shard[@]}" "$cand" >"$in_dir/_seq_n${JIDX}_gpu$g.log" 2>&1 &
    pids+=($!)
  done
  [ ${#pids[@]} -gt 0 ] && wait_all "${pids[@]}"
  popd >/dev/null
fi
echo "RNovA mn SeqFiller (job $JIDX/$NJOBS) DONE $(date +%T)"
