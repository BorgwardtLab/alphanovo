#!/bin/bash -l

# Script adapted from Wen-Feng Zang (Mann Lab) 2025
# Modified to support additional DIA-NN parameters for HLA/immunopeptidomics

#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --time=14-00:00:00 #Default max, overriden by --time from outer script
#SBATCH --job-name=diann

#SBATCH --output=./logs/%A_%a-%x-slurm.out

# Set up .NET runtime for reading Thermo .raw files
export DOTNET_ROOT=/fs/pool/pool-mann/dotnet8/.dotnet
export PATH=$PATH:$DOTNET_ROOT:$DOTNET_ROOT/tools

# Fail fast and exit on error
set -euo pipefail

echo "Parameters from outer script:"
echo "SLURM_ARRAY_TASK_ID: $SLURM_ARRAY_TASK_ID"
echo "DIANN search type: $SEARCH_TYPE"
echo "DIANN executable: $DIANN_EXE"
echo "Input file list: $FILELIST_PATH"
echo "Output directory: $OUT_DIR"
echo "Spectral library: $SPECLIB"
echo "FASTA file for reannotation (empty means no reannotation): $FASTA"
echo "mass_acc: $MASS_ACC"
echo "mass_acc_ms1: $MASS_ACC_MS1"
echo "scan_window: $SCAN_WINDOW"
echo "gen_lib: $gen_lib"
echo "use_quant (concerns second search): $use_quant"
echo "reanalyse (concerns second search): $reanalyse"
echo "DIANN threads: $threads"

# Additional parameters with defaults
echo "Additional parameters:"
echo "  min_pep_len: ${MIN_PEP_LEN:-7}"
echo "  max_pep_len: ${MAX_PEP_LEN:-30}"
echo "  min_pr_mz: ${MIN_PR_MZ:-300}"
echo "  max_pr_mz: ${MAX_PR_MZ:-1800}"
echo "  min_fr_mz: ${MIN_FR_MZ:-200}"
echo "  max_fr_mz: ${MAX_FR_MZ:-1800}"
echo "  min_pr_charge: ${MIN_PR_CHARGE:-1}"
echo "  max_pr_charge: ${MAX_PR_CHARGE:-4}"
echo "  missed_cleavages: ${MISSED_CLEAVAGES:-1}"
echo "  custom_mods: ${CUSTOM_MODS:-}"
echo "  full_unimod: ${FULL_UNIMOD:-no}"

# RAW_FILES are saved as a path in a csv file and converted to array here.
if [[ -f "$FILELIST_PATH" ]]; then
	mapfile -t RAW_FILES < <(tail -n +2 "$FILELIST_PATH" | cut -d',' -f2)
else
	echo "Error: .csv file with filepaths not found."
	exit 1
fi

# Handle the search type: run-level libraries and reports are saved if the search is a first search
if [[ "${SEARCH_TYPE}" == "first-search" ]]; then
    # Critical step: for the Nth job, the Nth file from the filelist is processed
    FILE=${RAW_FILES[$SLURM_ARRAY_TASK_ID]}
    OUTLIB=${OUT_DIR}/$(basename -- "${FILE}").lib.tsv
    OUTFILE=${OUT_DIR}/$(basename -- "${FILE}").tsv
else
    # The second search iterates over all files and hence does not need a task ID
    OUTFILE=${OUT_DIR}/report.tsv
    OUTLIB=${OUT_DIR}/report_lib.tsv
fi

echo "Output report will be: $OUTFILE"
echo "Output spectral library will be: $OUTLIB"

# Start putting together DIANN params
diann_params="\
--qvalue 0.01 \
--threads ${threads} \
--verbose 1 \
--relaxed-prot-inf \
--matrices \
--out ${OUTFILE} \
--temp ${OUT_DIR} \
--out-lib ${OUTLIB} \
--lib ${SPECLIB}"

# Only add mass accuracy if non-zero (0 means auto-detect, but CLI interprets it literally)
if [[ "${MASS_ACC}" != "0" ]]; then
    diann_params="${diann_params} --mass-acc ${MASS_ACC}"
fi
if [[ "${MASS_ACC_MS1}" != "0" ]]; then
    diann_params="${diann_params} --mass-acc-ms1 ${MASS_ACC_MS1}"
fi
# Only add scan window if non-zero
if [[ "${SCAN_WINDOW}" != "0" ]]; then
    diann_params="${diann_params} --window ${SCAN_WINDOW}"
fi

# Add peptide length limits
diann_params="${diann_params} --min-pep-len ${MIN_PEP_LEN:-7}"
diann_params="${diann_params} --max-pep-len ${MAX_PEP_LEN:-30}"

# Add precursor mass range
diann_params="${diann_params} --min-pr-mz ${MIN_PR_MZ:-300}"
diann_params="${diann_params} --max-pr-mz ${MAX_PR_MZ:-1800}"

# Add fragment mass range
diann_params="${diann_params} --min-fr-mz ${MIN_FR_MZ:-200}"
diann_params="${diann_params} --max-fr-mz ${MAX_FR_MZ:-1800}"

# Add charge range
diann_params="${diann_params} --min-pr-charge ${MIN_PR_CHARGE:-1}"
diann_params="${diann_params} --max-pr-charge ${MAX_PR_CHARGE:-4}"

# Add missed cleavages
diann_params="${diann_params} --missed-cleavages ${MISSED_CLEAVAGES:-1}"

# Add full UniMod database if requested
if [[ "${FULL_UNIMOD:-no}" == "yes" ]]; then
    diann_params="${diann_params} --full-unimod"
    echo "  Using full UniMod database"
fi

# Add custom modifications if provided
# Note: semicolons are used in config to avoid SLURM comma parsing issues, converted back here
if [[ -n "${CUSTOM_MODS:-}" ]]; then
    # Convert semicolons back to commas for DIA-NN
    CUSTOM_MODS_FIXED="${CUSTOM_MODS//;/,}"
    echo "  custom_mods (converted): ${CUSTOM_MODS_FIXED}"
    diann_params="${diann_params} ${CUSTOM_MODS_FIXED}"
fi

# Library generation has to be optional to avoid crashes with large cohorts
if [[ "${gen_lib}" == "yes" ]]; then
    diann_params=${diann_params}' --gen-spec-lib'
fi

# Existing quant files can be used if the search is second search
if [[ "${SEARCH_TYPE}" == "second-search" ]]; then
	echo "use_quant: ${use_quant}"
	if [[ "${use_quant}" == "yes" ]]; then
		diann_params=${diann_params}' --use-quant'
	fi
	echo "reanalyse: ${reanalyse}"
	if [[ "${reanalyse}" == "yes" ]]; then
		diann_params=${diann_params}' --reanalyse'
	fi
fi

# Handle reannotation with FASTA: if any existing ones are provided, they are added for reannotation
if [[ -f "${FASTA}" ]]; then
    fasta_params=' --fasta "'${FASTA}'"'
    diann_params=${diann_params}' --reannotate'${fasta_params}
    echo "Using FASTA for reannotation: ${FASTA}"
else
    echo "No valid FASTA file provided, skipping reannotation."
fi

# Report to the user all DIANN params that were set
echo "DIANN params: ${diann_params}"

# If the search is second search, all files should be added to the current processing run. Otherwise, only the current file as indexed by the sbatch array index is run
if [[ "${SEARCH_TYPE}" == "second-search" ]]; then
    for FILE in "${RAW_FILES[@]}"; do
        diann_params=${diann_params}' --f "'${FILE}'"'
    done
else
    diann_params=${diann_params}' --f "'${FILE}'"'
fi

echo "=================================================="

srun "${DIANN_EXE}" ${diann_params}

# Copy log to output directory
mkdir -p "${OUT_DIR}/logs"
cp "./logs/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}-${SLURM_JOB_NAME}-slurm.out" "${OUT_DIR}/logs/"
