#!/bin/bash
#SBATCH --job-name=rnova_five_v083
#SBATCH --partition=p.hpcl91
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100_pcie_2g.20gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=48:00:00
#SBATCH --array=0-4%4
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rnova_five_v083_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rnova_five_v083_%A_%a.err
set -euo pipefail
export PATH="/fs/home/hartout/.pixi/bin:$PATH"

if (( $# != 0 )); then
  echo "FATAL: this launcher accepts no positional arguments" >&2
  exit 64
fi

readonly REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
readonly SUITE_ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
readonly CELL=five_v083_deleaked
readonly CURATED_ROOT="$SUITE_ROOT/curated/five_v083_deleaked"
readonly LOG_ROOT="$SUITE_ROOT/logs"
readonly OUTPUT_ROOT="$SUITE_ROOT/predictions/RNoVA/$CELL"
readonly -a SPECIES=(
  Chromera_Velia
  Monodelphis_domestica
  N_crassa
  Oryzias_latipes
  Phaeodactylum_tricornutum
)

readonly TASK_ID="${SLURM_ARRAY_TASK_ID:?submit this launcher as its declared SLURM array}"
if [[ ! "$TASK_ID" =~ ^[0-4]$ ]]; then
  echo "FATAL: SLURM_ARRAY_TASK_ID must be in [0, 4], got '$TASK_ID'" >&2
  exit 64
fi
readonly SPECIES_NAME="${SPECIES[$TASK_ID]}"
readonly MGF="$CURATED_ROOT/mgf/$SPECIES_NAME.mgf"
readonly OUTPUT="$OUTPUT_ROOT/$SPECIES_NAME.csv"

cd "$REPO"
mkdir -p "$LOG_ROOT" "$OUTPUT_ROOT"
[[ -f "$MGF" ]] || { echo "FATAL: missing curated MGF: $MGF" >&2; exit 1; }

readonly EXPECTED_ROWS="$(grep -c '^BEGIN IONS' "$MGF")"
(( EXPECTED_ROWS > 0 )) || { echo "FATAL: curated MGF contains no spectra: $MGF" >&2; exit 1; }

if [[ -e "$OUTPUT" ]]; then
  [[ -f "$OUTPUT" ]] || { echo "FATAL: output path is not a regular file: $OUTPUT" >&2; exit 1; }
  readonly EXISTING_ROWS=$(( $(wc -l < "$OUTPUT") - 1 ))
  if (( EXISTING_ROWS == EXPECTED_ROWS )); then
    echo "SKIP: complete RNoVA output exists for $SPECIES_NAME ($EXISTING_ROWS/$EXPECTED_ROWS rows): $OUTPUT"
    exit 0
  fi
  echo "FATAL: refusing to overwrite incomplete RNoVA output for $SPECIES_NAME ($EXISTING_ROWS/$EXPECTED_ROWS rows): $OUTPUT" >&2
  exit 1
fi

echo "RUN: array=$TASK_ID species=$SPECIES_NAME spectra=$EXPECTED_ROWS output=$OUTPUT"
printf -v RUN_COMMAND 'bash %q %q %q' \
  "$REPO/experiments/benchmark/model_runners/rnova/run.sh" "$MGF" "$OUTPUT"
pixi run --frozen --no-install \
  --manifest-path experiments/benchmark/envs/pixi.toml \
  --environment rnova \
  bash -lc "$RUN_COMMAND"

[[ -f "$OUTPUT" ]] || { echo "FATAL: RNoVA did not create $OUTPUT" >&2; exit 1; }
readonly ACTUAL_ROWS=$(( $(wc -l < "$OUTPUT") - 1 ))
if (( ACTUAL_ROWS != EXPECTED_ROWS )); then
  echo "FATAL: RNoVA output row mismatch for $SPECIES_NAME ($ACTUAL_ROWS/$EXPECTED_ROWS): $OUTPUT" >&2
  exit 1
fi
echo "DONE: RNoVA $SPECIES_NAME ($ACTUAL_ROWS/$EXPECTED_ROWS rows): $OUTPUT"
