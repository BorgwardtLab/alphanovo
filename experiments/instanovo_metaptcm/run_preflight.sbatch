#!/bin/bash
#SBATCH --job-name=instanovo-preflight
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00

set -euo pipefail
source_dir=${1:?frozen source directory required}
environment_dir=${2:?environment directory required}
data_dir=${3:?converted data directory required}
output_dir=${4:?preflight output directory required}
shift 4
cd "$source_dir"
"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.freeze_source \
    --output-dir "$source_dir" --verify
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
unset S3_ENDPOINT AICHOR_LOGS_PATH AICHOR_OUTPUT_PATH
"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.local_only \
    "$source_dir/experiments/instanovo_metaptcm/train_trial.py" \
    --train-path "$data_dir/train/*.parquet" \
    --valid-path "$data_dir/validation/*.parquet" \
    --residues-path "$data_dir/residues.yaml" \
    --output-dir "$output_dir" --preflight-only "$@"

"$environment_dir/bin/python" - "$output_dir" <<'PY'
import json
import sys
from pathlib import Path

from experiments.instanovo_metaptcm.local_only import deny_remote_network

sys.addaudithook(deny_remote_network)

from experiments.instanovo_metaptcm.train_resumable import validate_input_counts
from omegaconf import OmegaConf

output = Path(sys.argv[1])
config = OmegaConf.load(output / "resolved_config.yaml")
receipt = json.loads((output / "preflight.json").read_text())
validate_input_counts(config, receipt)
print(json.dumps({"verified_input_rows": {
    split: receipt[split]["rows"] for split in ("training", "validation")
}}))
PY
