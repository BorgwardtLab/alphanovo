#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <input.mgf> <output.csv> <checkpoint>" >&2
  exit 64
fi

if [[ -z "${PIHELIXNOVO2_TMPDIR:-}" ]]; then
  echo "PIHELIXNOVO2_TMPDIR is required" >&2
  exit 64
fi

# Same hardware fault as pi-HelixNovo v1 (see model_runners/pihelixnovo/run.sh): this env's torch
# 1.13.1+cu117 ships cubins only to sm_86 with no PTX, so on an sm_90 Hopper card the CUB
# prefix-scan behind nonzero()/masked indexing returns garbage and PyTorch only warns. V2 rarely
# raises -- it writes a full-length native output whose prediction fields are ALL EMPTY and whose
# score column is one constant per 1024-spectrum predict batch. Job 5750690 lost 29 of 58
# ptm_holdout strata that way (L40S 7/7 healthy vs H100 11/40, Fisher p = 5.1e-4) and 18 of those
# 29 files passed the old score-range check, so nothing downstream flagged them. The interpreter
# checked here is the one run_helixnovo2 hands to main.py as --runtime-python.
"$CONDA_PREFIX/bin/python" - <<'PY'
import sys

import torch

if not torch.cuda.is_available():
    sys.exit("pi-HelixNovo2 requires a CUDA device")
major = torch.cuda.get_device_capability(0)[0]
archs = sorted(int(a.split("_")[1]) for a in torch.cuda.get_arch_list() if a.startswith("sm_"))
if not any(arch // 10 == major for arch in archs):
    sys.exit(
        f"refusing to run on {torch.cuda.get_device_name(0)} (sm_{major}x): this torch build only "
        f"has {archs}, so masked indexing returns garbage and predictions would be silently empty. "
        "Resubmit with --partition p.hpcl93 --gres gpu:l40s:1."
    )
PY

env -u LD_LIBRARY_PATH /fs/home/hartout/.local/bin/uv run --offline --frozen --no-sync \
  python -m experiments.benchmark.run_helixnovo2 \
  --source /fs/pool/pool-hartout/benchmark/helixnovo2/runtime/source \
  --config /fs/pool/pool-hartout/benchmark/helixnovo2/runtime/source/config.yaml \
  --checkpoint "$3" \
  --mgf "$1" \
  --output "$2" \
  --temp-dir "$PIHELIXNOVO2_TMPDIR" \
  --runtime-python "$CONDA_PREFIX/bin/python" \
  --no-filesystem-sandbox \
  --no-network-sandbox
