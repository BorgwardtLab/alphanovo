#!/bin/bash
#SBATCH -J rnovastep6
#SBATCH -p p.hpcl94c
#SBATCH -c 12
#SBATCH --mem=40G
#SBATCH -t 06:00:00
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench/logs/rnovastep6_%A.log
# Step 6 (global FDR stage 2) + adapt to predictions, for the HLA-I RNovA bench. CPU-only: SeqFiller
# (step 5) is run separately (oversubscribed, on GPUs) and this closes out the pipeline once its
# *_rnova_denovo_seq.csv are all present. Class-I binder recovery runs as a chained finalize job.
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench
IN=$BENCH/mgf_rnova
SHARED=experiments/immunopeptidomics/shared
RNOVA=/fs/pool/pool-hartout/tools/RNovA
export PATH=/fs/pool/pool-hartout/venvs/rnova/bin:$PATH

echo "=== Step 6/6: FDR stage 2 $(date) ==="
cd "$RNOVA"
# FDR_stage1 wrote *_path_001fdr.csv but FDR-stage2 reads *_path_node_path001fdr.csv; bridge (idempotent).
for f in "$IN"/*_rnova_denovo_path_001fdr.csv; do
  [ -e "$f" ] && ln -sf "$(basename "$f")" "${f/_path_001fdr.csv/_path_node_path001fdr.csv}"
done
python FDR-stage2.py "$IN" "$IN/decoy_mgf"

echo "=== adapt RNovA -> predictions $(date) ==="
cd "$REPO"
mkdir -p "$BENCH/predictions/rnova"
shopt -s nullglob
for f in "$IN"/*_rnova_denovo_seq001fdr.csv; do
  uv run python "$SHARED/external_to_predictions.py" rnova "$f" "$BENCH/predictions/rnova"
done

echo "=== recall eval (eval_rnova_overall.csv / _curve.csv) $(date) ==="
uv run python "$SHARED/eval_model.py" "$BENCH/predictions/rnova" "$BENCH/pxd6939_hla1_gt.parquet" "$BENCH/eval_rnova"
echo "RNOVA HLA1 STEP6 + PREDICTIONS + EVAL DONE $(date)"
