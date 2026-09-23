#!/usr/bin/env bash
# Multi-GPU RNovA: native code is single-GPU (local_rank hardcoded 0), but PathSearcher/SeqFiller
# process a list of MGFs independently, so we shard files across N pinned GPU processes.
# Internal path-quality filtering and discovery stay global; final peptide FDR is not applied.
# Usage: rnova_sharded.sh <in_dir> <useunimod:true|false> <k> <ngpu>
set -euo pipefail

in_dir="$1"; useunimod="$2"; k="$3"; NGPU="${4:-4}"
RNOVA=/fs/pool/pool-hartout/tools/RNovA
decoy_dir="$in_dir/decoy_mgf"; mkdir -p "$decoy_dir"
cd "$RNOVA"

wait_all() {  # wait on all pids, fail if any nonzero
  local rc=0
  for p in "$@"; do wait "$p" || rc=1; done
  [ "$rc" -eq 0 ] || { echo "ERROR: a sharded process failed" >&2; exit 1; }
}

echo "Step 1/5: decoy gen (per-file; RNovA's generator only emits the last file of a folder) $(date +%T)"
gen_decoy() {  # one decoy per target, via a single-file temp folder; skip if already present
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

mapfile -t ALL < <(ls "$in_dir"/*.mgf "$decoy_dir"/*.mgf)
echo "total mgfs: ${#ALL[@]} sharded across $NGPU GPUs"

echo "Step 2/5: PathSearcher (sharded, resumable) $(date +%T)"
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

echo "Step 3/5: internal path-quality FDR $(date +%T)"
python FDR_stage1.py "$in_dir" "$decoy_dir"
# The native workflow reads the longer spelling of the stage-one output path.
for f in "$in_dir"/*_rnova_denovo_path_001fdr.csv; do
  [ -e "$f" ] && ln -sf "$(basename "$f")" "${f/_path_001fdr.csv/_path_node_path001fdr.csv}"
done

workflow_args=(--topk-ptm "$k")
[ "$useunimod" == "true" ] && workflow_args=(--use-unimod --topk-ptm "$k")
echo "Step 4/5: clustering/alignment $(date +%T)"
# Discovery failures cannot be relabelled as evidence for an unmodified vocabulary.
python workflow.py "$in_dir/*_rnova_denovo_path_node_path001fdr.csv" "${workflow_args[@]}" \
  2>&1 | tee "$in_dir/discovery.log"
topk_ptm=$(python - "$in_dir/discovery.log" <<'PY'
import sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text().splitlines()
values = [line.partition(":")[2].strip() for line in lines if line.startswith("topk_ptm_annotation:")]
if len(values) != 1:
    raise ValueError("native discovery must report exactly one candidate annotation")
print(values[0])
PY
)
printf '%s\n' "$in_dir"/*_rnova_denovo_path_node_path001fdr.csv > "$in_dir/discovery_inputs.txt"
cand="A;C|UniMod:4;D;E;F;G;H;K;L;M;N;P;Q;R;S;T;V;W;Y"
[ -n "$topk_ptm" ] && cand="$cand;${topk_ptm}"
printf 'use_unimod=%s\ntopk=%s\ncandidates=%s\n' "$useunimod" "$k" "$cand" > "$in_dir/discovery_candidates.txt"
echo "Step 5/5: SeqFiller (sharded), candidates recorded in discovery_candidates.txt $(date +%T)"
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

echo "RNovA sharded pipeline DONE $(date +%T)"
