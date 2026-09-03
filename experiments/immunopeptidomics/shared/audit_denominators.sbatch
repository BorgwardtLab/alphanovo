#!/bin/bash
#SBATCH -J evalaudit
#SBATCH -p p.hpcl94c
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/logs/evalaudit_%j.log
# Gate between `eval_matrix.sbatch` and `render_panels.sbatch`: assert that every model of every
# benchmark variant was scored on the same labelled spectra before any panel is drawn from those tables.
#
# It exits non-zero on a denominator disagreement, a missing eval table or a shared-run list that no
# longer matches the registry, so chaining the render with `--dependency=afterok` means a panel is never
# rendered from tables that are not comparable. That failure is otherwise invisible: a figure with one
# model scored on a different spectrum population looks exactly like a figure where that model is worse.
set -euo pipefail
cd "${EVAL_REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite}"
uv run python -m experiments.immunopeptidomics.shared.audit_denominators
echo "AUDIT PASSED $(date +%T)"
