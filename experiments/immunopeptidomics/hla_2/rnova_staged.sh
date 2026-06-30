#!/usr/bin/env bash
# Stage-gated RNovA: identical pipeline to rnova_sharded.sh, but runs only stages FROM_STAGE..TO_STAGE.
# RNovA's GPU-only stages are 2 (PathSearcher, CUDA FlashAttention) and 5 (SeqFiller, cuda-pinned); the
# rest -- 1 decoy gen, 3 FDR1, 4 clustering, 6 FDR2 -- are CPU-only. Splitting the run by stage lets the
# CPU stages go to CPU nodes (no idle GPU reservation) and only the GPU stages hold GPUs. The cand string
# (Step 4 -> Step 5) is persisted to $in_dir/_cand.txt so stages can run as separate SLURM jobs.
# Usage: FROM_STAGE=3 TO_STAGE=4 rnova_staged.sh <in_dir> <useunimod:true|false> <k> <ngpu>
set -euo pipefail

in_dir="$1"; useunimod="$2"; k="$3"; NGPU="${4:-4}"
FROM=${FROM_STAGE:-1}; TO=${TO_STAGE:-6}
on(){ [ "$FROM" -le "$1" ] && [ "$TO" -ge "$1" ]; }
RNOVA=/fs/pool/pool-hartout/tools/RNovA
decoy_dir="$in_dir/decoy_mgf"; mkdir -p "$decoy_dir"
cd "$RNOVA"

wait_all() {
  local rc=0
  for p in "$@"; do wait "$p" || rc=1; done
  [ "$rc" -eq 0 ] || { echo "ERROR: a sharded process failed" >&2; exit 1; }
}

if on 1; then
  echo "Step 1/6: decoy gen $(date +%T)"
  gen_decoy() {
    local mgf="$1"
    local out="$RNOVA_DECOY_DIR/$(basename "$mgf").decoy_random0.40.mgf"
    [ -s "$out" ] && return 0
    local tmp; tmp=$(mktemp -d)
    ln -s "$mgf" "$tmp/$(basename "$mgf")"
    python "$RNOVA/decoy_spectrum_generator.py" "$tmp" "$RNOVA_DECOY_DIR" >/dev/null 2>&1
    rm -rf "$tmp"
  }
  export -f gen_decoy; export RNOVA RNOVA_DECOY_DIR="$decoy_dir"
  ls "$in_dir"/*.mgf | xargs -P 16 -I{} bash -c 'gen_decoy "$@"' _ {}
  echo "  decoys: $(ls "$decoy_dir"/*.decoy_random0.40.mgf 2>/dev/null | wc -l) of $(ls "$in_dir"/*.mgf | wc -l)"
fi

mapfile -t ALL < <(ls "$in_dir"/*.mgf "$decoy_dir"/*.mgf)
echo "total mgfs: ${#ALL[@]} (stages $FROM-$TO, ngpu=$NGPU)"

if on 2; then
  echo "Step 2/6: PathSearcher (sharded, resumable) $(date +%T)"
  pushd RNovA_PathSearcher_Inference >/dev/null
  pids=()
  for ((g=0; g<NGPU; g++)); do
    shard=()
    for ((i=g; i<${#ALL[@]}; i+=NGPU)); do
      f="${ALL[$i]}"; [ -s "${f%.mgf}_rnova_denovo_path.csv" ] || shard+=("$f")
    done
    [ ${#shard[@]} -eq 0 ] && continue
    CUDA_VISIBLE_DEVICES=$g python Inference_Node.py "${shard[@]}" >"$in_dir/_path_gpu$g.log" 2>&1 &
    pids+=($!)
  done
  [ ${#pids[@]} -gt 0 ] && wait_all "${pids[@]}"
  popd >/dev/null
fi

if on 3; then
  echo "Step 3/6: FDR stage 1 $(date +%T)"
  python FDR_stage1.py "$in_dir" "$decoy_dir"
  for f in "$in_dir"/*_rnova_denovo_path_001fdr.csv; do
    [ -e "$f" ] && ln -sf "$(basename "$f")" "${f/_path_001fdr.csv/_path_node_path001fdr.csv}"
  done
fi

if on 4; then
  echo "Step 4/6: clustering/alignment $(date +%T)"
  workflow_args=(--topk-ptm "$k")
  [ "$useunimod" == "true" ] && workflow_args=(--use-unimod --topk-ptm "$k")
  topk_ptm=$(python workflow.py "$in_dir/*_rnova_denovo_path_node_path001fdr.csv" "${workflow_args[@]}" 2>/dev/null \
    | awk -F': ' '/^topk_ptm_annotation: /{print $2}' || true)
  cand="A;C|UniMod:4;D;E;F;G;H;K;L;M;N;P;Q;R;S;T;V;W;Y"
  [ -n "$topk_ptm" ] && cand="$cand;${topk_ptm}"
  echo "$cand" > "$in_dir/_cand.txt"
  echo "  cand persisted -> $in_dir/_cand.txt : $cand"
fi

if on 5; then
  echo "Step 5/6: SeqFiller (sharded, resumable) $(date +%T)"
  cand=$(cat "$in_dir/_cand.txt" 2>/dev/null || echo "A;C|UniMod:4;D;E;F;G;H;K;L;M;N;P;Q;R;S;T;V;W;Y")
  pushd RNovA_SeqFiller_Inference >/dev/null
  pids=()
  for ((g=0; g<NGPU; g++)); do
    shard=()
    for ((i=g; i<${#ALL[@]}; i+=NGPU)); do
      f="${ALL[$i]}"; [ -s "${f%.mgf}_rnova_denovo_seq.csv" ] || shard+=("$f")
    done
    [ ${#shard[@]} -eq 0 ] && continue
    CUDA_VISIBLE_DEVICES=$g python Inference_Sequence.py "${shard[@]}" "$cand" >"$in_dir/_seq_gpu$g.log" 2>&1 &
    pids+=($!)
  done
  [ ${#pids[@]} -gt 0 ] && wait_all "${pids[@]}"
  popd >/dev/null
fi

if on 6; then
  echo "Step 6/6: FDR stage 2 $(date +%T)"
  python FDR-stage2.py "$in_dir" "$decoy_dir"
fi
echo "RNovA staged ($FROM-$TO) DONE $(date +%T)"
