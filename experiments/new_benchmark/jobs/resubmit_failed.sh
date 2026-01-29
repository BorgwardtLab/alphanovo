#!/bin/bash
# Resubmit failed AlphaNovo jobs on p.hpcl94g partition

ALPHANOVO_DIR="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark"
CHECKPOINT="/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/last.ckpt"
OUTPUT_DIR="$ALPHANOVO_DIR/monodelphis/predictions"
LOGS_DIR="$ALPHANOVO_DIR/monodelphis/logs"
BATCH_SIZE=32

# Failed files: indices 5, 11, 17, 20, 23
declare -A FAILED_FILES
FAILED_FILES[5]="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/monodelphis/hdf/20241216_ECL1_JBMR_SA_Chymotrypsin_GPF670_740_Organism7.hdf"
FAILED_FILES[11]="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/monodelphis/hdf/20241216_ECL1_JBMR_SA_Elastase_GPF575_620_Organism7.hdf"
FAILED_FILES[17]="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/monodelphis/hdf/20241216_ECL1_JBMR_SA_ProteinaseK_GPF460_530_Organism7.hdf"
FAILED_FILES[20]="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/monodelphis/hdf/20241216_ECL1_JBMR_SA_ProteinaseK_GPF620_670_Organism7.hdf"
FAILED_FILES[23]="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/monodelphis/hdf/20241216_ECL1_JBMR_SA_ProteinaseK_GPF850_1350_Organism7.hdf"

for idx in "${!FAILED_FILES[@]}"; do
    HDF_FILE="${FAILED_FILES[$idx]}"
    JOB_NAME="alphanovo_r$idx"

    echo "Submitting $JOB_NAME for file index $idx"

    sbatch --job-name="$JOB_NAME" \
           --partition=p.hpcl94g \
           --time=02:00:00 \
           --mem=64G \
           --cpus-per-task=8 \
           --gres=gpu:1 \
           --output="$LOGS_DIR/${JOB_NAME}_%j.out" \
           --error="$LOGS_DIR/${JOB_NAME}_%j.err" \
           <<EOF
#!/bin/bash
set -euo pipefail

echo "Running AlphaNovo inference (resubmit file $idx)"
echo "Start time: \$(date)"
echo "Node: \$(hostname)"
echo "GPU info:"
nvidia-smi

cd $ALPHANOVO_DIR

echo "Processing: $HDF_FILE"

uv run python scripts/inference.py \
    inference.model.checkpoint="$CHECKPOINT" \
    inference.peak_path="$HDF_FILE" \
    inference.output_path="$OUTPUT_DIR" \
    inference.save_speclib=false \
    model.dim_model=512 \
    loaders.val.batch_size=$BATCH_SIZE \
    logs.wandb.enable=false

BASENAME=\$(basename "$HDF_FILE" .hdf)
if [ -f "$OUTPUT_DIR/\${BASENAME}_predictions.csv" ]; then
    mv "$OUTPUT_DIR/\${BASENAME}_predictions.csv" "$OUTPUT_DIR/predictions_file_${idx}.csv"
    echo "Created: $OUTPUT_DIR/predictions_file_${idx}.csv"
fi

echo "File $idx complete"
echo "End time: \$(date)"
EOF
done

echo "Submitted all failed jobs"
