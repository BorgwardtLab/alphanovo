#!/bin/bash
logs_path_prefix="/fs/pool/pool-mann-borgwardt/alphapeptseq/logs/n_peaks_exp/"
declare -A peaks=(
    ["0"]="150"
    ["1"]="475"
    ["2"]="800"
    ["3"]="1000"
    ["4"]="1200"
)

declare -A checkpoints=(
    ["0"]="${logs_path_prefix}/n_peaks_150/2025-05-25_16-36-19/checkpoints/last.ckpt"
    ["1"]="${logs_path_prefix}/n_peaks_475/2025-05-25_16-36-19/checkpoints/last.ckpt"
    ["2"]="${logs_path_prefix}/n_peaks_800/2025-05-25_16-36-29/checkpoints/last.ckpt"
    ["3"]="${logs_path_prefix}/n_peaks_1000/2025-05-25_16-36-29/checkpoints/last.ckpt"
    ["4"]="${logs_path_prefix}/n_peaks_1200/2025-05-25_16-37-17/checkpoints/last.ckpt"
)

inference_dataset=("nine_sp_filtered", "nine_sp_unfiltered")

# Launch job for 1000 peaks model only
for i in {0..4}; do
    for dataset in ${inference_dataset[@]}; do
        /fs/pool/pool-hartout/.conda/envs/alphapeptseq/bin/python experiments/species_benchmark/nine_species_benchmark.py \
            logs.wandb.enable=false \
            inference.model.checkpoint=${checkpoints[$i]} \
            preprocessing.n_peaks=${peaks[$i]} \
            inference.compute.submitit.partition=p.hpcl93 \
            inference.compute.submitit.folder=logs/inference/nine_species_${dataset}_n_peaks_${peaks[$i]} \
            inference.compute.submitit.gres=gpu:1 \
            inference.compute.submitit.job_name=nine_species_${dataset}_n_peaks_${peaks[$i]} \
            inference=${dataset} \
            inference.results.path=/fs/pool/pool-mann-borgwardt/alphapeptseq/inference/${dataset}/n_peaks_${peaks[$i]}/ \
            inference.results.filename=${dataset}_n_peaks_${peaks[$i]}_results.csv \
            loaders=l40 &
    done
done
wait

echo "All jobs completed"
