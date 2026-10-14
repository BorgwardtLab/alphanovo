#!/bin/bash
#SBATCH --job-name=instanovo-tracking-smoke
#SBATCH --partition=gpudev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --signal=B:USR1@180

set -euo pipefail

source_dir=${1:?frozen package snapshot root required}
environment_dir=${2:?environment directory required}
data_dir=${3:?converted dataset directory required}
output_dir=${4:?fresh tracking smoke directory required}
preflight_receipt=${5:?complete preflight receipt required}
python_bin="$environment_dir/bin/python"
cd "$source_dir"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1 NEPTUNE_MODE=offline
unset S3_ENDPOINT AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
unset AICHOR_LOGS_PATH AICHOR_OUTPUT_PATH NEPTUNE_API_TOKEN WANDB_API_KEY

"$python_bin" -m experiments.instanovo_metaptcm.freeze_source \
    --output-dir "$source_dir" --verify

"$python_bin" - "$output_dir" "$data_dir" <<'PY'
import sys
from pathlib import Path

import yaml
from experiments.instanovo_metaptcm.recovery_io import atomic_replace_file
from experiments.instanovo_metaptcm.run_paths import validate_output_directory

data = Path(sys.argv[2])
output = validate_output_directory(Path(sys.argv[1]), str(data / "train" / "*.parquet"),
                                   str(data / "validation" / "*.parquet"), data / "residues.yaml")
output.mkdir(parents=True, exist_ok=True)
config_path = output / "tracking_smoke_config.yaml"
if config_path.exists() or (output / "tracking_state.json").exists():
    raise FileExistsError("Tracking smoke requires a fresh local output directory")
config = yaml.safe_load(Path("experiments/instanovo_metaptcm/config/production.yaml").read_text())
config["validate_before_training"] = False
temporary = output / ".tracking_smoke_config.yaml.pending"
temporary.write_text(yaml.safe_dump(config, sort_keys=False))
atomic_replace_file(temporary, config_path)
PY

tracker_pid=""
interrupted=0
forward_signal() {
    interrupted=1
    if [[ -n "$tracker_pid" ]]; then
        kill -s "$1" "$tracker_pid" 2>/dev/null || true
    fi
}
trap 'forward_signal USR1' USR1
trap 'forward_signal TERM' TERM

run_attempt() {
    local resume_mode=$1
    shift
    "$python_bin" -m experiments.instanovo_metaptcm.track_training \
        --train-path "$data_dir/train/*.parquet" \
        --valid-path "$data_dir/validation/*.parquet" \
        --residues-path "$data_dir/residues.yaml" \
        --preflight-receipt "$preflight_receipt" \
        --output-dir "$output_dir" --config "$output_dir/tracking_smoke_config.yaml" \
        --total-steps 6 --batch-size 128 --resume "$resume_mode" \
        --checkpoint-seconds 3600 --max-seconds 240 --checkpoint-grace-seconds 120 \
        --entity pjhartout --project instanovo-metaptcm "$@" &
    tracker_pid=$!
    result=1
    for wait_attempt in {1..64}; do
        set +e
        wait "$tracker_pid"
        result=$?
        set -e
        if ! kill -0 "$tracker_pid" 2>/dev/null; then
            break
        fi
    done
    if kill -0 "$tracker_pid" 2>/dev/null; then
        forward_signal TERM
        exit 1
    fi
    tracker_pid=""
    if [[ "$interrupted" -ne 0 ]]; then
        printf 'Tracking smoke interrupted after checkpoint grace; inspect the local ledger.\n'
        exit 75
    fi
}

run_attempt none --stop-after-steps 3
if [[ "$result" -ne 75 ]]; then
    printf 'First tracking attempt returned %s; expected checkpointed pause 75.\n' "$result"
    exit 1
fi

"$python_bin" - "$output_dir" <<'PY'
import json
import sys
from pathlib import Path

import wandb
from experiments.instanovo_metaptcm.recovery_io import atomic_write_json

output = Path(sys.argv[1])
ledger = json.loads((output / "tracking_state.json").read_text())
summary = json.loads((output / "training_summary.json").read_text())
expected = {"entity": "pjhartout", "authenticated_username": "pjhartout",
            "project": "instanovo-metaptcm", "status": "paused", "remote_initialized": True}
if any(ledger.get(key) != value for key, value in expected.items()):
    raise ValueError("Paused tracking ledger has an unexpected owner or status")
if not ledger["run_id"] or ledger["last_logged_global_step"] != 3:
    raise ValueError("Paused tracking ledger must contain exactly three successful updates")
if summary["status"] != "paused" or summary["global_step"] != 3 or summary["exit_code"] != 75:
    raise ValueError("Native trainer did not commit the three-update pause")
api = wandb.Api(overrides={"base_url": "https://api.wandb.ai"}, timeout=20)
if api.viewer.username != "pjhartout":
    raise PermissionError("Tracking smoke credentials belong to a different user")
atomic_write_json(output / "tracking_recovery_smoke.json",
                  {"status": "paused_verified", "run_id": ledger["run_id"],
                   "tracking_nonce": ledger["tracking_nonce"], "first_exit_code": 75,
                   "authenticated_username": "pjhartout", "entity": "pjhartout",
                   "project": "instanovo-metaptcm", "first_completed_updates": 3})
PY

run_attempt auto
if [[ "$result" -ne 0 ]]; then
    printf 'Resumed tracking attempt returned %s; expected completion 0.\n' "$result"
    exit 1
fi

"$python_bin" - "$output_dir" <<'PY'
import json
import sys
from pathlib import Path

import wandb
from experiments.instanovo_metaptcm.recovery_io import atomic_write_json

output = Path(sys.argv[1])
receipt_path = output / "tracking_recovery_smoke.json"
receipt = json.loads(receipt_path.read_text())
ledger = json.loads((output / "tracking_state.json").read_text())
summary = json.loads((output / "training_summary.json").read_text())
expected = {"entity": "pjhartout", "authenticated_username": "pjhartout",
            "project": "instanovo-metaptcm", "status": "complete", "remote_initialized": True,
            "run_id": receipt["run_id"], "tracking_nonce": receipt["tracking_nonce"],
            "last_logged_global_step": 6}
if any(ledger.get(key) != value for key, value in expected.items()):
    raise ValueError("Resumed tracking ledger changed run identity or did not complete six updates")
if summary["status"] != "complete" or summary["global_step"] != 6 or summary["exit_code"] != 0:
    raise ValueError("Native trainer did not finish the six-update tracking smoke")
api = wandb.Api(overrides={"base_url": "https://api.wandb.ai"}, timeout=20)
if api.viewer.username != "pjhartout":
    raise PermissionError("Tracking smoke credentials belong to a different user")
remote = api.run(f"pjhartout/instanovo-metaptcm/{receipt['run_id']}")
if remote.id != receipt["run_id"] or remote.config["tracking_nonce"] != receipt["tracking_nonce"]:
    raise ValueError("Remote tracking run changed its reserved identity")
if remote.config["batch_size"] != 128 or remote.config["total_steps"] != 6:
    raise ValueError("Remote tracking run has a different training recipe")
if not (Path(summary["checkpoint"]) / "scaler.pt").is_file():
    raise ValueError("Native FP16 checkpoint is missing its saved gradient scaler")
receipt.update(status="passed", second_exit_code=0, completed_updates=6,
               run_url=ledger["url"], batch_size=128, native_fp16=True,
               uploaded_artifacts=False, verification_override="validate_before_training=false")
atomic_write_json(receipt_path, receipt)
print(json.dumps({"status": "passed", "run_url": ledger["url"], "receipt": str(receipt_path)}))
PY
