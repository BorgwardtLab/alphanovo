#!/usr/bin/env bash
# Oversubscribed multi-node RNovA SeqFiller (Step 5 only). A single batch=1 process uses ~17% GPU /
# ~3% GPU-mem (knapsack-mask CPU work starves the card), so we run PROCS_PER_GPU batch=1 processes per
# physical GPU to fill the idle cycles -- ~2.5x throughput, output byte-identical to one process (each
# process IS the validated batch=1; batching itself degrades RNovA, verified). Combine with multi-node
# (N_JOBS/JOB_IDX) to also split across nodes. Resumable (skips done seq.csv). cand from _cand.txt.
# Env: RN_DIR, FROM_STAGE, TO_STAGE (use 5), RN_NGPU, N_JOBS, JOB_IDX, PROCS_PER_GPU.
set -euo pipefail

in_dir="$1"; useunimod="$2"; k="$3"; NGPU="${4:-4}"
NJOBS=${N_JOBS:-1}; JIDX=${JOB_IDX:-0}; PPG=${PROCS_PER_GPU:-4}
RNOVA=/fs/pool/pool-hartout/tools/RNovA
decoy_dir="$in_dir/decoy_mgf"; mkdir -p "$decoy_dir"
cd "$RNOVA"

wait_all() {
  local rc=0
  for p in "$@"; do wait "$p" || rc=1; done
  [ "$rc" -eq 0 ] || { echo "ERROR: a sharded process failed" >&2; exit 1; }
}

mapfile -t ALL < <(ls "$in_dir"/*.mgf "$decoy_dir"/*.mgf)
cand=$(cat "$in_dir/_cand.txt" 2>/dev/null || echo "A;C|UniMod:4;D;E;F;G;H;K;L;M;N;P;Q;R;S;T;V;W;Y")

# this node's global file subset (multi-node split)
SUBSET=()
for ((i=0; i<${#ALL[@]}; i++)); do [ $((i % NJOBS)) -eq "$JIDX" ] && SUBSET+=("${ALL[$i]}"); done

NPROC=$((NGPU * PPG))
echo "Step 5/6: SeqFiller oversub -- node ${JIDX}/${NJOBS} handles ${#SUBSET[@]} files, ${NPROC} procs (${PPG}/gpu x ${NGPU} gpu) $(date +%T)"
pushd RNovA_SeqFiller_Inference >/dev/null
pids=()
for ((p=0; p<NPROC; p++)); do
  gpu=$((p % NGPU))
  shard=()
  for ((i=p; i<${#SUBSET[@]}; i+=NPROC)); do
    f="${SUBSET[$i]}"; [ -s "${f%.mgf}_rnova_denovo_seq.csv" ] || shard+=("$f")
  done
  [ ${#shard[@]} -eq 0 ] && continue
  CUDA_VISIBLE_DEVICES=$gpu python Inference_Sequence.py "${shard[@]}" "$cand" >"$in_dir/_seq_n${JIDX}_p${p}.log" 2>&1 &
  pids+=($!)
done
[ ${#pids[@]} -gt 0 ] && wait_all "${pids[@]}"
popd >/dev/null
echo "RNovA oversub SeqFiller (node ${JIDX}/${NJOBS}) DONE $(date +%T)"
