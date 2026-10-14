#!/bin/bash
#SBATCH --job-name=instanovo-native-schema
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00

set -euo pipefail
source_dir=${1:?frozen source directory required}
environment_dir=${2:?environment directory required}
preflight_receipt=${3:?complete preflight receipt required}
output_dir=${4:?schema audit output directory required}
cd "$source_dir"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1
"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.freeze_source \
    --output-dir "$source_dir" --verify

"$environment_dir/bin/python" - "$preflight_receipt" "$output_dir" <<'PY'
import json
import sys
import time
from itertools import islice
from pathlib import Path

from experiments.instanovo_metaptcm.local_only import deny_remote_network

sys.addaudithook(deny_remote_network)

from datasets import Value
from experiments.instanovo_metaptcm.native_schema import native_boolean_schema
from experiments.instanovo_metaptcm.recovery_io import atomic_write_json, file_sha256
from experiments.instanovo_metaptcm.run_paths import validate_output_directory
from instanovo.utils.data_handler import SpectrumDataFrame

receipt_path = Path(sys.argv[1])
receipt = json.loads(receipt_path.read_text())
paths = {split: [entry["path"] for entry in receipt[split]["files"]]
         for split in ("training", "validation")}
output = validate_output_directory(Path(sys.argv[2]), paths["training"],
                                  paths["validation"], Path(receipt["residues"]["path"]))
started = time.monotonic()
report = {"preflight_sha256": file_sha256(receipt_path), "splits": {}}
for split, files in paths.items():
    with native_boolean_schema():
        schema = SpectrumDataFrame._get_unified_schema(files)
        assert schema["source_empty_spectrum"] == Value("bool")
        sdf = SpectrumDataFrame.load(files[:1], lazy=True, shuffle=False, is_annotated=True)
        dataset = sdf.to_dataset(force_unified_schema=True)
    rows = list(islice(dataset, 2))
    assert len(rows) == 2
    assert all(type(row["source_empty_spectrum"]) is bool for row in rows)
    report["splits"][split] = {"shards": len(files), "schema_columns": len(schema),
                               "native_streaming_rows_checked": len(rows)}
report["wall_seconds"] = time.monotonic() - started
report["status"] = "passed"
atomic_write_json(output / "native_schema_audit.json", report)
print(json.dumps(report))
PY
