#!/bin/bash
#SBATCH --job-name=pixienv
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/pixienv_%j.out

# Solve and install every MHC-predictor environment, then fetch the weights that are not shipped in a wheel.
# Compute nodes have internet, and this pulls torch twice plus TensorFlow, so it does not belong on the login
# node.
#
#   sbatch experiments/immunopeptidomics/envs/mhc_predictors/install.sbatch
set -euo pipefail
cd "${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline}"

MANIFEST=experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml
export PIXI_CACHE_DIR="${PIXI_CACHE_DIR:-/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/.pixi_cache}"

echo "=== solve + install (all environments) ==="
pixi install --manifest-path "$MANIFEST" --all

echo "=== installed versions ==="
for env in mhcflurry mhcnuggets peptdeep bigmhc; do
  echo "--- $env"
  pixi run --manifest-path "$MANIFEST" -e "$env" python - <<'EOF'
import sys
from importlib.metadata import distributions
keep = {"mhcflurry", "mhcnuggets", "peptdeep", "alphabase", "torch", "tensorflow", "keras", "numpy", "pandas"}
have = {d.metadata["Name"].lower(): d.version for d in distributions()}
print("   python", sys.version.split()[0], "|", " ".join(f"{k}={have[k]}" for k in sorted(keep & set(have))))
EOF
done

echo "=== MHCflurry weights ==="
pixi run --manifest-path "$MANIFEST" -e mhcflurry fetch-weights

echo "PIXI ENVS DONE $(date +%T)"
