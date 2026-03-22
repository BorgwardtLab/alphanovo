#!/bin/bash
#SBATCH --job-name=mo_smoke
#SBATCH --partition=p.hpcl93
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/mo_smoke_%j.out
#SBATCH --error=logs/mo_smoke_%j.err

set -euo pipefail

cd /fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo

mkdir -p logs

echo "=== Multi-objective smoke test ==="
echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Date: $(date)"
echo ""

# Short training run: 200 steps, 1 GPU, all MO losses enabled, no wandb/comet
# Using adamw optimizer since Muon requires PyTorch >= 2.10
uv run python scripts/train.py \
    compute.devices=1 \
    compute.n_workers=4 \
    optimizer=adamw \
    optimizer.lr=3e-4 \
    training.max_steps=200 \
    training.max_epochs=999 \
    training.warmup_iters=20 \
    training.accumulate_grad_batches=1 \
    training.val_check_interval=1.0 \
    training.precision=bf16-mixed \
    training.multi_objective.enabled=true \
    training.multi_objective.contrastive.enabled=true \
    training.multi_objective.fragment_annotation.enabled=true \
    training.multi_objective.precursor_mass.enabled=true \
    training.multi_objective.charge_prediction.enabled=true \
    training.multi_objective.masked_peak.enabled=true \
    training.multi_objective.precursor_detection.enabled=false \
    training.checkpoint.save_top_k=null \
    loaders.train_batch_size=32 \
    loaders.val_batch_size=32 \
    logs.wandb.enable=false \
    logs.comet.enable=false \
    logs.system_resource_logger=false \
    logs.memory_usage.enable=false \
    logs.rich_progress_bar=false \
    logs.log_every_n_steps=10 \
    logs.path=logs/mo_smoke_test
