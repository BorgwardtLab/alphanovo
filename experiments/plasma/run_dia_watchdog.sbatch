#!/bin/bash
# Write one status file for the DIA chain once its last stage ends, whatever the outcome.
#
# The chain's stages depend on each other, so a failure part way through leaves the rest cancelled
# and nothing saying so except three separate sacct queries. This job runs after the last stage
# terminates in any state and records every stage's exit state beside the outputs, so the morning
# question "did it work" has a file to answer it.
#
# Submit it gated on the last stage:
#   sbatch --dependency=afterany:<analysis job id> \
#     --export=ALL,SPECLIB=<id>,SEARCH=<id>,ANALYSIS=<id>,COHORT=<dir> \
#     experiments/plasma/run_dia_watchdog.sbatch
#SBATCH -p p.hpcl94c
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --job-name=jbd_dia_status
#SBATCH --output=logs/slurm_logs/jbd_dia_status_%j.out
#SBATCH --error=logs/slurm_logs/jbd_dia_status_%j.err

set -euo pipefail
: "${SPECLIB:?set SPECLIB to the speclib job id}"
: "${SEARCH:?set SEARCH to the search job id}"
: "${ANALYSIS:?set ANALYSIS to the analysis job id}"
: "${COHORT:?set COHORT to the cohort output directory}"

STATUS="$COHORT/dia_search_status.txt"
{
    echo "written: $(date -Is)"
    echo
    echo "stage states"
    sacct -j "$SPECLIB,$SEARCH,$ANALYSIS" --format=JobID%14,JobName%18,State,ExitCode,Elapsed | head -20
    echo
    echo "outputs"
    for artifact in extended.fasta speclib.tsv speclib.tsv.speclib.hdf; do
        if [ -e "$COHORT/$artifact" ]; then
            echo "  ok      $artifact ($(du -h "$COHORT/$artifact" | cut -f1))"
        else
            echo "  MISSING $artifact"
        fi
    done
    for report in "$COHORT"/search_*_diann/report.parquet; do
        if [ -e "$report" ]; then
            echo "  ok      $(basename "$(dirname "$report")")/report.parquet ($(du -h "$report" | cut -f1))"
        else
            echo "  MISSING search report under $COHORT"
        fi
    done
    if [ -e "$COHORT/dia_search_report.txt" ]; then
        echo
        echo "analysis report"
        cat "$COHORT/dia_search_report.txt"
    else
        echo "  MISSING dia_search_report.txt"
    fi
} >"$STATUS"

echo "wrote $STATUS"
cat "$STATUS"
