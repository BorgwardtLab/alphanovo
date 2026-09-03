#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <input.mgf> <output.csv> <checkpoint>" >&2
  exit 64
fi

mgf=$1
out=$2
checkpoint=$3

# The authors' torch 1.13.1+cu117 runtime ships cubins only up to sm_86 and no PTX, so on an sm_90
# Hopper card there is neither a cubin nor anything to JIT from. PyTorch only warns, and the CUB
# prefix-scan behind nonzero()/masked indexing then returns garbage instead of failing: in
# pi-HelixNovo/denovo/model.py:758 `tokens[~decoded]` selects 0 of 456 rows while `decoded.all()`
# is still False, so depthcharge/components/transformers.py:419 raises "received an empty list of
# sequences". When the same corruption does not raise it is worse -- the run writes a full-length
# native output of EMPTY predictions scored 0.0, indistinguishable downstream from a real result.
# ptm_holdout/dileu4plex_s came out 432/432 empty that way on hpcl9403. Fail loudly instead.
# L40S is sm_89 and runs the sm_86 cubins cleanly: submit this arm with
# --partition p.hpcl93 --gres gpu:l40s:1, as reinference.sbatch:18-30 already requires.
python - <<'PY'
import sys

import torch

if not torch.cuda.is_available():
    sys.exit("pi-HelixNovo requires a CUDA device")
major = torch.cuda.get_device_capability(0)[0]
archs = sorted(int(a.split("_")[1]) for a in torch.cuda.get_arch_list() if a.startswith("sm_"))
if not any(arch // 10 == major for arch in archs):
    sys.exit(
        f"refusing to run on {torch.cuda.get_device_name(0)} (sm_{major}x): this torch build only "
        f"has {archs}, so masked indexing returns garbage and predictions would be silently empty. "
        "Resubmit with --partition p.hpcl93 --gres gpu:l40s:1."
    )
PY

out_dir=$(dirname "$out")
out_base=$(basename "$out" .csv)
mkdir -p "$out_dir"
rm -f "$out" "$out_dir/$out_base"*_denovo.txt
cd experiments/benchmark/envs/helixnovo/pi-HelixNovo
python main.py \
  --mode=denovo \
  --config=config.yaml \
  --gpu=0 \
  --output="$out" \
  --peak_path="$mgf" \
  --model="$checkpoint"
env -u LD_LIBRARY_PATH "$PIXI_PROJECT_ROOT/../../../../.venv/bin/python" \
  "$PIXI_PROJECT_ROOT/../../helixnovo_to_csv.py" "$out"
