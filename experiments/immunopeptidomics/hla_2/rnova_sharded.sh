#!/usr/bin/env bash
# Multi-GPU RNovA: native code is single-GPU (local_rank hardcoded 0), but PathSearcher/SeqFiller
# process a list of MGFs independently, so we shard files across N GPUs (one process per GPU, pinned
# via CUDA_VISIBLE_DEVICES). The FDR/clustering stages are CPU + global, so they run once.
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

echo "Step 1/6: decoy gen (per-file; RNovA's generator only emits the last file of a folder) $(date +%T)"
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

echo "Step 3/6: FDR stage 1 $(date +%T)"
python FDR_stage1.py "$in_dir" "$decoy_dir"
# RNovA release name mismatch: FDR_stage1 writes *_rnova_denovo_path_001fdr.csv, but workflow.py and
# FDR-stage2 read *_rnova_denovo_path_node_path001fdr.csv (identical content). Bridge with symlinks.
for f in "$in_dir"/*_rnova_denovo_path_001fdr.csv; do
  [ -e "$f" ] && ln -sf "$(basename "$f")" "${f/_path_001fdr.csv/_path_node_path001fdr.csv}"
done

workflow_args=(--topk-ptm "$k")
[ "$useunimod" == "true" ] && workflow_args=(--use-unimod --topk-ptm "$k")
echo "Step 4/6: clustering/alignment $(date +%T)"
# workflow.py (open-PTM clustering) crashes with "No objects to concatenate" on data with no PTMs
# (HLA peptides are largely unmodified). Tolerate it and fall back to the standard residue set --
# we only need RNovA's backbone sequencing for this comparison, not its open-PTM discovery.
# workflow.py takes a SINGLE pep_path glob string and globs internally; pass it quoted so the shell
# doesn't expand 39 files into 39 positional args ("unrecognized arguments").
topk_ptm=$(python workflow.py "$in_dir/*_rnova_denovo_path_node_path001fdr.csv" "${workflow_args[@]}" 2>/dev/null \
  | awk -F': ' '/^topk_ptm_annotation: /{print $2}' || true)
cand="A;C|UniMod:4;D;E;F;G;H;K;L;M;N;P;Q;R;S;T;V;W;Y"
[ -n "$topk_ptm" ] && cand="$cand;${topk_ptm}"
echo "Step 5/6: SeqFiller (sharded) topk_ptm='${topk_ptm:-<none, standard residues>}' $(date +%T)"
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

echo "Step 6/6: FDR stage 2 $(date +%T)"
python FDR-stage2.py "$in_dir" "$decoy_dir"
echo "RNovA sharded pipeline DONE $(date +%T)"
