#!/usr/bin/env bash
# Example script to submit multiple jobs with different hardware configurations
# Usage: ./submit_multiple_hardware_configs.sh

# Define hardware configurations
declare -A CONFIGS=(
    # Config name: "gpu_type:num_gpus:cpus_per_gpu:mem_per_gpu:partition"
    ["h100_single"]="h100:1:12:243G:p.hpcl91"
    ["h100_quad"]="h100:4:12:243G:p.hpcl91"
    ["h200_quad"]="h200:4:12:243G:p.hpcl91"
    ["h100_dual"]="h100:2:12:243G:p.hpcl94g"
)

# Base script template (you can also use your existing training script)
BASE_SCRIPT="experiments/reducers/training_run_dais.sh"

# Submit each configuration
for config_name in "${!CONFIGS[@]}"; do
    IFS=':' read -r gpu_type num_gpus cpus_per_gpu mem_per_gpu partition <<< "${CONFIGS[$config_name]}"

    echo "Submitting job: ${config_name}"
    echo "  GPU: ${gpu_type}, Count: ${num_gpus}, CPUs: ${cpus_per_gpu}, Mem: ${mem_per_gpu}, Partition: ${partition}"

    # Submit with overridden SBATCH directives
    JOB_ID=$(sbatch \
        --job-name="anovo_${config_name}" \
        --gres="gpu:${gpu_type}:${num_gpus}" \
        --cpus-per-gpu="${cpus_per_gpu}" \
        --mem-per-gpu="${mem_per_gpu}" \
        --partition="${partition}" \
        --parsable \
        "${BASE_SCRIPT}")

    echo "  Submitted as job ID: ${JOB_ID}"
    echo ""
done

echo "All jobs submitted!"
