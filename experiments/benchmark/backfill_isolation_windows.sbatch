#!/bin/bash
# Backfill isolation-window columns into the five-species cell, one array task per species.
#
# The published cell has no isolation windows, so `precursor_match_mode='window'` refuses to load
# it. This reads each staged acquisition, takes one window per MS2 scan, and writes a mirrored
# `_isowin` cell carrying the three columns the window path requires.
#
# Runs from the rawiso pixi env, not the project uv env: reading Thermo .raw needs alpharaw plus
# mono, which the project env does not carry. The extraction itself lives beside that env in
# `iso_extract.py`, which `backfill_five_species_cell.py` imports, so the working directory has to
# be the env directory.
#
# The join key is `source_spec_idx`, NOT `spec_idx` -- this cell was re-indexed when it was built.
# Measured on one Monodelphis run: source_spec_idx covers 100% of rows with retention-time delta
# exactly 0.0, while spec_idx covers 70% with a median rt delta of 11 minutes. Both look like
# plausible indices, so this is checked rather than assumed (see probe_monodelphis_key.py).
#
# CPU-only and I/O bound -> p.hpcl94c per the cluster CoC. Measured ~6 min for Monodelphis's 24
# acquisitions (15.3 GiB), so an hour per task is ample headroom.
#SBATCH --job-name=iso_backfill
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/iso_backfill_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/iso_backfill_%A_%a.err
set -euo pipefail

RAWISO="${RAWISO:?set RAWISO to the prepared rawiso Pixi project}"
PY=$RAWISO/.pixi/envs/default/bin/python

read -r -a SPECIES <<< "${BENCH_SPECIES:-Chromera_Velia Monodelphis_domestica N_crassa Oryzias_latipes Phaeodactylum_tricornutum}"
NAME=${SPECIES[$SLURM_ARRAY_TASK_ID]}

cd "$RAWISO"
echo "[$(date +%H:%M:%S)] backfilling $NAME on $(hostname)"
exec "$PY" backfill_five_species_cell.py "$NAME"
