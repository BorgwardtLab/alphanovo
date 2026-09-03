#!/bin/bash
#SBATCH --job-name=bench_build_envs
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --array=0-7%4
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/build_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/build_%a.err

# Best-effort build of one competitor pixi env per array task. Never fails the
# array: each env's outcome is recorded in experiments/benchmark/envs/<env>/STATUS.md
# so a broken toolchain/Drive-weight just drops that model (per suite design).
set -uo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
export PATH="/fs/home/hartout/.pixi/bin:$PATH"
cd "$REPO" || exit 1

ENVS=(adanovo casanovo contranovo ctc helixnovo instanovo modanovo rnova)
env="${ENVS[$SLURM_ARRAY_TASK_ID]}"
MANIFEST="experiments/benchmark/envs/pixi.toml"
dir="experiments/benchmark/envs/$env"
weights="$BENCH/models/$env"
status_file="$dir/STATUS.md"
mkdir -p "$weights"

echo "=== building env: $env on $(hostname) ==="
ok=true

# 1) resolve the pixi env (one named environment inside the shared workspace)
pixi install --manifest-path "$MANIFEST" -e "$env" || ok=false

# 2) from-source clone/build (ctcdecode / Cython / flash-attn / submodules)
if [ -f "$dir/setup.sh" ]; then
  bash "$dir/setup.sh" "$weights" || ok=false
fi

# 3) fetch checkpoints
if [ -f "$dir/fetch.sh" ]; then
  bash "$dir/fetch.sh" "$weights" || ok=false
fi

# 4) run the contract smoke task if the env resolved
smoke="skipped"
if [ -d "experiments/benchmark/envs/.pixi/envs/$env" ]; then
  if pixi run --manifest-path "$MANIFEST" -e "$env" version >/dev/null 2>&1 \
     || pixi run --manifest-path "$MANIFEST" -e "$env" smoke >/dev/null 2>&1; then
    smoke="ok"
  else
    smoke="failed"; ok=false
  fi
fi

if $ok && [ "$smoke" = "ok" ]; then
  result="BUILT"
else
  result="FAILED"
fi

{
  echo "# $env env build status: $result"
  echo
  echo "- date: $(date -Iseconds)"
  echo "- host: $(hostname)"
  echo "- pixi env resolved: $([ -d "experiments/benchmark/envs/.pixi/envs/$env" ] && echo yes || echo no)"
  echo "- smoke task: $smoke"
  echo "- weights dir: $weights"
  echo
  echo "If FAILED: this model is dropped from the benchmark table (no fabricated"
  echo "numbers). See the slurm build log for the failing step; common causes are"
  echo "Google-Drive-only weights needing a manual fetch, or a CUDA/Cython/flash-attn"
  echo "build that needs a GPU/toolchain not present on the CPU build node."
} > "$status_file"

echo "=== $env -> $result (smoke=$smoke) ==="
exit 0
