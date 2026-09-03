#!/usr/bin/env bash
#SBATCH --job-name=pxd006939-confirm
#SBATCH --partition=p.hpcl94c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=02:00:00
#SBATCH --array=1-91%8
#SBATCH --nice=10000
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd006939_alphanovo_per_run_fasta/search_confirmation/slurm/%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd006939_alphanovo_per_run_fasta/search_confirmation/slurm/%A_%a.err

set -euo pipefail

ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd006939_alphanovo_per_run_fasta/search_confirmation
IMAGE="$ROOT/tools/fragpipe-23.1.sif"
FRAGPIPE_HOME="$ROOT/tools/fragpipe-23.1"
TOOLS=/fs/pool/pool-mann-projects/Lebedev/tools/fragpipe-23.1/tools
PHILOSOPHER="$TOOLS/Philosopher/philosopher-v5.1.2"
DIANN="$TOOLS/diann/1.8.2_beta_8/linux/diann-1.8.1.8"
MSFRAGGER="$TOOLS/MSFragger-4.3.jar"
TASKS="$ROOT/tasks.tsv"
TASK_ID=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}
JOB_ID=${SLURM_JOB_ID:?SLURM_JOB_ID is required}
THREADS=32

[[ "$TASK_ID" =~ ^[1-9][0-9]*$ ]] || { echo "invalid task id: $TASK_ID" >&2; exit 64; }
(( TASK_ID <= 91 )) || { echo "task id exceeds 91: $TASK_ID" >&2; exit 64; }
[[ ${SLURM_CPUS_PER_TASK:?SLURM_CPUS_PER_TASK is required} -eq 16 ]] || {
    echo "expected 16 allocated CPU cores" >&2
    exit 64
}
for path in "$IMAGE" "$PHILOSOPHER" "$DIANN" "$MSFRAGGER" "$TASKS"; do
    [[ -r "$path" ]] || { echo "required search artifact is unreadable: $path" >&2; exit 66; }
done
[[ -x "$PHILOSOPHER" && -x "$DIANN" ]] || { echo "bundled search executable is not executable" >&2; exit 66; }
sha256sum --check --strict "$ROOT/tools/search-tool.sha256"

task_row=$(sed -n "$((TASK_ID + 1))p" "$TASKS")
[[ -n "$task_row" ]] || { echo "task $TASK_ID is absent from $TASKS" >&2; exit 65; }
IFS=$'\t' read -r line hla_class rawbase raw_file raw_bytes target_fasta target_sha256 target_bytes target_records appended_records decoy_fasta workflow prepared_manifest output_dir extra <<< "$task_row"
[[ "$line" == "$TASK_ID" && -z "${extra:-}" ]] || { echo "malformed task row $TASK_ID" >&2; exit 65; }
for value in "$raw_file" "$target_fasta" "$decoy_fasta" "$workflow" "$prepared_manifest" "$output_dir"; do
    [[ "$value" == /fs/* ]] || { echo "task $TASK_ID contains a non-/fs path: $value" >&2; exit 65; }
done
[[ -f "$raw_file" && $(stat -c %s "$raw_file") == "$raw_bytes" ]] || { echo "raw input size mismatch: $raw_file" >&2; exit 65; }
[[ -f "$target_fasta" && $(stat -c %s "$target_fasta") == "$target_bytes" ]] || { echo "target FASTA size mismatch: $target_fasta" >&2; exit 65; }
actual_target_sha256=$(sha256sum "$target_fasta")
[[ ${actual_target_sha256%% *} == "$target_sha256" ]] || { echo "target FASTA digest mismatch: $target_fasta" >&2; exit 65; }
[[ ! -e "$output_dir" ]] || { echo "refusing to overwrite existing output: $output_dir" >&2; exit 73; }

stem=$(printf '%03d_%s' "$TASK_ID" "$rawbase")
# prepare.py writes tasks.tsv, manifests/ and workflows/; the directories the search itself writes
# into are this script's to create. A fresh bundle has none of them, and the per-task lock below is a
# bare mkdir precisely so that it is atomic, which means it cannot create its own parent and reports
# a missing locks/ as "task is locked". Create the parents here -- never the lock, which would
# destroy the mutual exclusion that stops two array tasks sharing one run.
mkdir -p "$ROOT/locks" "$ROOT/out" "$ROOT/work"
lock_dir="$ROOT/locks/$stem"
mkdir "$lock_dir" || { echo "task is locked: $lock_dir" >&2; exit 75; }
printf '%s\t%s\t%s\n' "$JOB_ID" "$(hostname)" "$(date --iso-8601=seconds)" > "$lock_dir/owner.tsv"
release_lock() {
    rm -f "$lock_dir/owner.tsv"
    rmdir "$lock_dir"
}
trap release_lock EXIT

if [[ ! -f "$decoy_fasta" ]]; then
    db_dir=${decoy_fasta%/*}
    db_stage="${db_dir}.stage-${JOB_ID}"
    [[ ! -e "$db_dir" && ! -e "$db_stage" ]] || { echo "database staging path already exists" >&2; exit 73; }
    mkdir -p "$db_stage"
    apptainer exec --cleanenv --bind /fs:/fs "$IMAGE" \
        /bin/bash -c 'cd "$1" && "$2" workspace --init && "$2" database --custom "$3" --contamprefix "" --prefix rev_' \
        bash "$db_stage" "$PHILOSOPHER" "$target_fasta"
    shopt -s nullglob
    decoy_candidates=("$db_stage"/*decoys*.fas)
    (( ${#decoy_candidates[@]} == 1 )) || { echo "expected one generated decoy FASTA; found ${#decoy_candidates[@]}" >&2; exit 70; }
    mv "${decoy_candidates[0]}" "$db_stage/database.fas"
    total_headers=$(grep -c '^>' "$db_stage/database.fas")
    decoy_headers=$(grep -c '^>rev_' "$db_stage/database.fas")
    (( total_headers == target_records * 2 )) || { echo "target-decoy database record count mismatch" >&2; exit 70; }
    (( decoy_headers == target_records )) || { echo "decoy database record count mismatch" >&2; exit 70; }
    printf '%s\t%s\t%s\t%s\n' "$target_sha256" "$target_records" "$total_headers" "$decoy_headers" > "$db_stage/database.audit.tsv"
    mv "$db_stage" "$db_dir"
fi
[[ -f "$decoy_fasta" ]] || { echo "decoy FASTA is missing: $decoy_fasta" >&2; exit 66; }
IFS=$'\t' read -r audited_target_sha256 audited_target_records audited_total_records audited_decoy_records < "${decoy_fasta%/*}/database.audit.tsv"
[[ "$audited_target_sha256" == "$target_sha256" && "$audited_target_records" == "$target_records" ]] || {
    echo "decoy database audit disagrees with task manifest" >&2
    exit 65
}
(( audited_total_records == target_records * 2 && audited_decoy_records == target_records )) || {
    echo "decoy database audit has invalid record counts" >&2
    exit 65
}

attempt_dir="$ROOT/work/$stem/${JOB_ID}_${TASK_ID}"
[[ ! -e "$attempt_dir" ]] || { echo "attempt path already exists: $attempt_dir" >&2; exit 73; }
mkdir -p "$attempt_dir/home" "$attempt_dir/input" "$attempt_dir/result"
staged_raw="$attempt_dir/input/${rawbase}.raw"
: > "$staged_raw"
raw_file_real=$(realpath "$raw_file")
staged_raw_real=$(realpath "$staged_raw")
experiment=${rawbase//-/_}
printf '%s\t%s\t\tDDA\n' "$staged_raw" "$experiment" > "$attempt_dir/input.fp-manifest"
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$TASK_ID" "$hla_class" "$rawbase" "$raw_file" "$target_fasta" "$target_sha256" > "$attempt_dir/task.audit.tsv"

export OMP_NUM_THREADS=$THREADS
apptainer exec --cleanenv --bind /fs:/fs --bind "$raw_file_real:$staged_raw_real:ro" \
    --env FRAGPIPE_OPTS="-Duser.home=$attempt_dir/home" \
    --env JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 \
    --env LC_ALL=C \
    --env LANG=C \
    --env OMP_NUM_THREADS="$THREADS" \
    "$IMAGE" "$FRAGPIPE_HOME/bin/fragpipe" \
    --headless \
    --workflow "$workflow" \
    --manifest "$attempt_dir/input.fp-manifest" \
    --workdir "$attempt_dir/result" \
    --ram 200 \
    --threads "$THREADS" \
    --config-tools-folder "$TOOLS" \
    --config-diann "$DIANN" \
    --config-python /usr/bin/python3

result_dir="$attempt_dir/result/$experiment"
for name in psm.tsv peptide.tsv ion.tsv; do
    [[ -s "$result_dir/$name" ]] || { echo "FragPipe did not produce $result_dir/$name" >&2; exit 70; }
done
mv "$attempt_dir/result" "$output_dir"
printf '%s\t%s\t%s\t%s\n' "$TASK_ID" "$JOB_ID" "$(date --iso-8601=seconds)" "$output_dir" > "$attempt_dir/complete.tsv"
echo "[ok] task=$TASK_ID class=$hla_class rawbase=$rawbase output=$output_dir"
