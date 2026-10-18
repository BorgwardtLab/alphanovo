#!/bin/bash
# Score the PTM cell and render its supplementary panels, queued behind the inference arrays.
#
# Submit with a dependency on every inference array, e.g.
#   sbatch --dependency=afterany:<h100>:<mig2g>:<mig1g>:<l40s> ptm_holdout_finalize.sbatch
#
# `afterany`, not `afterok`: a single competitor/stratum task failing must not strand the other 57
# strata. This script instead checks coverage itself and reports what is missing, so an incomplete
# run produces a named gap rather than a silently thin panel.
#
# CPU-only. `score_cell` parses each stratum's ground truth once for every model, so the cost scales
# with the cell (139,420 stratum-rows), not with the model count.
#SBATCH --job-name=ptm_finalize
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/ptm_finalize_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/ptm_finalize_%j.err
set -uo pipefail

REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
BENCH="${BENCHMARK_SUITE_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628}"
CELL=ptm_holdout

cd "$REPO" || exit 1

echo "[$(date +%H:%M:%S)] coverage before scoring"
uv run --frozen python - <<'PY'
from pathlib import Path
from experiments.benchmark.registry import CFG, load_datasets, load_models
from experiments.benchmark.staging import bench_root, prediction_dir

cell = load_datasets(CFG / "datasets.yaml")["ptm_holdout"]
models = load_models(CFG / "models.yaml")
expected = len(list(cell.mgf_dir.glob("*.mgf")))
root = bench_root("20260628")
for model in models.values():
    if not model.applies_to("ptm_holdout"):
        continue
    pdir = prediction_dir(root, model.name, "ptm_holdout")
    got = len([p for p in pdir.glob("*") if p.suffix != ".log"]) if pdir.exists() else 0
    flag = "OK " if got >= expected else "GAP"
    print(f"  {flag} {model.name:14s} {got:3d}/{expected}")
PY

echo "[$(date +%H:%M:%S)] scoring $CELL competitors"
uv run --frozen python -m experiments.benchmark.score_cell "$CELL" --workers 6 || exit 1

# score_cell covers competitors only. AlphaNovo is scored from its own saved token IDs against the
# pinned alphabet contract, and without this its per-species `<species>_metrics.csv` never exists,
# so `aggregate_suite._complete_alphanovo_species` finds 0/58 complete pairs and the whole
# aggregate fails. This is what blocked the 2026-08-20 run.
echo "[$(date +%H:%M:%S)] scoring $CELL AlphaNovo"
uv run --frozen python - <<'PY' || exit 1
from pathlib import Path

from experiments.benchmark.registry import CFG, load_datasets, load_models
from experiments.benchmark.score_alphanovo_subset import score_prediction_directory
from external_model_evals.alphanovo import load_alphabet_contract
from experiments.benchmark.staging import bench_root, prediction_dir

model = load_models(CFG / "models.yaml")["AlphaNovo"]
cell = load_datasets(CFG / "datasets.yaml")["ptm_holdout"]
contract = model.alphabet_contract_for(cell.key)
if contract is None:
    raise ValueError(f"{model.name}/{cell.key} requires a saved alphabet contract")
alphabet = load_alphabet_contract(contract)
if cell.hdf_dir is None:
    raise ValueError(f"{model.name}/{cell.key} requires HDF references for scoring")
counts = score_prediction_directory(
    prediction_dir(bench_root("20260628"), "AlphaNovo", cell.key),
    cell.hdf_dir,
    alphabet,
    reference_repair=cell.reference_repair,
)
print(f"AlphaNovo per-species metrics: {len(counts)} strata, {sum(counts.values()):,} spectra")
PY

echo "[$(date +%H:%M:%S)] aggregating"
uv run --frozen python -m experiments.benchmark.aggregate_suite --runtag 20260628 --no-aggregate-only || exit 1

echo "[$(date +%H:%M:%S)] rendering panels"
# Single-command Typer app: the command name collapses away, so pass options only, never `render`.
uv run --frozen python -m experiments.benchmark.ptm_holdout_panels \
  --out-dir "$REPO/outputs/supplementary_figures/ptm_holdout_v083" || exit 1

echo "[$(date +%H:%M:%S)] done"
ls -la "$REPO/outputs/supplementary_figures/ptm_holdout_v083"
