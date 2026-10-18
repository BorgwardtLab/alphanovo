#!/usr/bin/env bash
set -euo pipefail
export UV_NO_SYNC=1

if [[ $# -ne 12 ]]; then
  echo "usage: $0 <input-hdf-dir> <output-dir> <cell> <checkpoint> <n-beams> <n-return> <method> <batch-size> <multi-objective> <source-root|-> <source-revision|-> <precursor-match-mode>" >&2
  exit 64
fi

hdf_dir=$1
output_dir=${2%/}
cell=$3
checkpoint=$4
n_beams=$5
num_return_sequences=$6
prediction_method=$7
batch_size=$8
multi_objective=$9
source_root=${10}
source_revision=${11}
# How the precursor is bounded during constrained decoding. window reads the per-spectrum isolation
# window, so it only works on a cell whose HDF carries the isolation-window columns; the cell
# declares which it supports, because only the cell knows.
precursor_match_mode=${12}
if [[ "$precursor_match_mode" != "ppm" && "$precursor_match_mode" != "window" ]]; then
  echo "precursor match mode must be ppm or window, got: $precursor_match_mode" >&2
  exit 64
fi
if [[ -z "$output_dir" ]]; then
  echo "output directory must not be the filesystem root" >&2
  exit 64
fi
shopt -s nullglob
reference_hdfs=("$hdf_dir"/*.hdf)
if [[ -f "$hdf_dir" ]]; then
  reference_hdfs=("$hdf_dir")
fi
for reference_hdf in "${reference_hdfs[@]}"; do
  species=$(basename "$reference_hdf" .hdf)
  prediction="$output_dir/$species/${species}_predictions.csv"
  if [[ -e "$prediction" || -L "$prediction" ]]; then
    echo "use a fresh AlphaNovo prediction path; existing output: $prediction" >&2
    exit 73
  fi
done
hydra_root=${ALPHANOVO_HYDRA_ROOT:-"${output_dir}.hydra"}

if [[ "$multi_objective" != "true" && "$multi_objective" != "false" ]]; then
  echo "multi-objective must be true or false, got: $multi_objective" >&2
  exit 64
fi

stage_inputs() {
  local staged_input="${output_dir}.inputs"
  if [[ -f "$hdf_dir" ]]; then
    staged_input="$staged_input/$(basename "$hdf_dir")"
  fi
  uv run --no-sync python -m experiments.benchmark.precursor_inputs stage "$hdf_dir" "$staged_input"
  hdf_dir="$staged_input"
}

if [[ "$source_root" == "-" ]]; then
  if [[ "$source_revision" != "-" ]]; then
    echo "source revision requires a source root" >&2
    exit 64
  fi
  if [[ "$multi_objective" == "true" ]]; then
    echo "multi-objective checkpoints require their tracked source root" >&2
    exit 64
  fi
  stage_inputs
  uv run --no-sync python -m experiments.benchmark.run_alphanovo \
    inference=benchmark_suite \
    "hydra.run.dir=$hydra_root/$cell" \
    "inference.model.checkpoint=$checkpoint" \
    "inference.species_data_root=$hdf_dir" \
    "inference.results.path=$output_dir" \
    "inference.results.filename=${cell}_alphanovo.csv" \
    "inference.precursor_match_mode=$precursor_match_mode" \
    inference.compute_metrics=false \
    "model.n_beams=$n_beams" \
    "model.num_return_sequences=$num_return_sequences" \
    "model.prediction_method=$prediction_method" \
    logs.wandb.enable=false \
    logs.comet.enable=false \
    data.dataset_type=in_memory \
    preprocessing.min_sequence_coverage=0 \
    training.multi_objective.enabled=false \
    training.multi_objective.fragment_annotation.enabled=false \
    training.multi_objective.composition.enabled=false \
    "loaders.val_batch_size=$batch_size"
  exit
fi
if [[ "$source_revision" == "-" ]]; then
  echo "source root requires an exact source revision" >&2
  exit 64
fi


inference_script="$source_root/scripts/inference.py"
if [[ ! -f "$inference_script" ]]; then
  echo "AlphaNovo inference script does not exist: $inference_script" >&2
  exit 66
fi
if ! actual_revision=$(git -C "$source_root" rev-parse HEAD); then
  echo "cannot resolve AlphaNovo source revision under: $source_root" >&2
  exit 66
fi
if [[ "$actual_revision" != "$source_revision" ]]; then
  echo "AlphaNovo source revision mismatch: expected $source_revision, got $actual_revision" >&2
  exit 65
fi
if ! git -C "$source_root" diff --quiet || ! git -C "$source_root" diff --cached --quiet; then
  echo "AlphaNovo source contains tracked modifications: $source_root" >&2
  exit 65
fi

stage_inputs
if [[ -f "$hdf_dir" ]]; then
  hdf_paths=("$hdf_dir")
else
  shopt -s nullglob
  hdf_paths=("$hdf_dir"/*.hdf)
fi
if [[ ${#hdf_paths[@]} -eq 0 ]]; then
  echo "no HDF inputs found under: $hdf_dir" >&2
  exit 66
fi

for hdf_path in "${hdf_paths[@]}"; do
  species=$(basename "$hdf_path" .hdf)
  species_output="$output_dir/$species"
  species_hydra_root="$hydra_root/$species"
  (
    cd "$source_root"
    PYTHONPATH="$source_root${PYTHONPATH:+:$PYTHONPATH}" uv run --offline --frozen python scripts/inference.py \
      "hydra.run.dir=$species_hydra_root" \
      "inference.model.checkpoint=$checkpoint" \
      "inference.peak_path=$hdf_path" \
      "inference.output_path=$species_output" \
      "inference.precursor_match_mode=$precursor_match_mode" \
      inference.save_speclib=false \
      inference.compute_metrics=false \
      model.varlen=false \
      "model.prediction_method=$prediction_method" \
      "model.n_beams=$n_beams" \
      "model.num_return_sequences=$num_return_sequences" \
      data.dataset_type=in_memory \
      preprocessing.min_sequence_coverage=0 \
      "training.multi_objective.enabled=$multi_objective" \
      "loaders.val_batch_size=$batch_size" \
      logs.wandb.enable=false \
      logs.comet.enable=false
  )
done
