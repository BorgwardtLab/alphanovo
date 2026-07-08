#!/bin/bash -l
# Script based on an initial version by Wen-Feng Zeng (Mann Lab) 2025
# Modified to support additional DIA-NN parameters for HLA/immunopeptidomics

# Set locale to "C" for consistent, language-independent behavior across nodes
export LC_ALL=C

# Create logs directory if it does not exist
mkdir -p ./logs

# Fail fast and exit on error
set -euo pipefail

### DEFAULT RUN PARAMETERS ###
max_parallel=20
skip_first_search=no
skip_second_search=no
partition=""
nodelist=""
files=""
config=""

### PARSE COMMAND LINE ARGUMENTS ###
while [[ "$#" -gt 0 ]]; do
       case $1 in
		--files) files="$2"; shift ;;
		--config) config="$2"; shift;;
		--max_parallel) max_parallel="$2"; shift;;
		--skip_first_search) skip_first_search="$2"; shift ;;
		--skip_second_search) skip_second_search="$2"; shift ;;
		*) echo "Unknown parameter: $1"; exit 1 ;;
        esac
        shift
done

### LOAD DIANN PARAMETERS FROM CONFIG###
if [[ -z "${config}" ]]; then
    echo "Error: --config is required."
    exit 1
fi

if [[ -z "${files}" ]]; then
    echo "Error: --files is required."
    exit 1
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SUBMIT_DIANN_JOBS="submit_diann_jobs.sh"
if [[ ! -f "${SUBMIT_DIANN_JOBS}" ]]; then
    SUBMIT_DIANN_JOBS="${SCRIPT_DIR}/submit_diann_jobs.sh"
fi

if [[ ! -f "${SUBMIT_DIANN_JOBS}" ]]; then
    echo "Error: submit_diann_jobs.sh not found in current directory or ${SCRIPT_DIR}."
    exit 1
fi

if [[ -f "$config" ]]; then
    source "$config"
else
    echo "Config file $config not found!"
    exit 1
fi

# If no input file list directory is specified, use the default one
if [[ -z "${INPUT_FILELIST_DIR:-}" ]]; then
	INPUT_FILELIST_DIR="$(pwd)"
fi

# If no output directory is specified, use the default one
if [[ -z "${OUT_DIR:-}" ]]; then
    OUT_DIR="$(pwd)"
fi

# Sanitize directory paths to avoid double slashes
INPUT_FILELIST_DIR="${INPUT_FILELIST_DIR%/}"
OUT_DIR="${OUT_DIR%/}"

### ECHO CURRENT RUN PARAMETERS ###
echo "Loading filepaths from: $files"
echo "Loaded parameters from config file $config:"
echo "    Input file list directory: $INPUT_FILELIST_DIR"
echo "    Output directory: $OUT_DIR"
echo "    Spectral library: $SPECLIB"
echo "    FASTA file: $FASTA"
echo "    DIANN executable: $DIANN_EXE"
echo "    mass_acc: $mass_acc"
echo "    mass_acc_ms1: $mass_acc_ms1"
echo "    scan_window: $scan_window"
echo "    reanalyse (concerns second search): $reanalyse"
echo "    use_quant (concerns second search): $use_quant"
echo "    gen_lib: $gen_lib"
echo "    Number of first search CPUs: $cpus_first_search"
echo "    Memory of first search: $mem_first_search"
echo "    Time limit for first search: $time_first_search"
echo "    Number of second search CPUs: $cpus_second_search"
echo "    Memory of second search: $mem_second_search"
echo "    Time limit for second search: $time_second_search"
echo "Additional parameters:"
echo "    min_pep_len: ${min_pep_len:-7}"
echo "    max_pep_len: ${max_pep_len:-30}"
echo "    min_pr_mz: ${min_pr_mz:-300}"
echo "    max_pr_mz: ${max_pr_mz:-1800}"
echo "    min_fr_mz: ${min_fr_mz:-200}"
echo "    max_fr_mz: ${max_fr_mz:-1800}"
echo "    min_pr_charge: ${min_pr_charge:-1}"
echo "    max_pr_charge: ${max_pr_charge:-4}"
echo "    missed_cleavages: ${missed_cleavages:-1}"
echo "    custom_mods: ${custom_mods:-}"
echo "Slurm partition(s): ${partition:-}"
echo "Slurm nodelist: ${nodelist:-}"
echo "Slurm array, i.e. max. parallel jobs: $max_parallel"
echo "Skip first search: $skip_first_search"
echo "Skip second search: $skip_second_search"

# Read rawfile paths from .csv, skip headers and take the second column.
input_filelist_path="${INPUT_FILELIST_DIR}/${files}"
mapfile -t RAW_FILES < <(tail -n +2 "${input_filelist_path}" | cut -d',' -f2)

# Iterate over all input files and check if they exist
missing=()
for filepath in "${RAW_FILES[@]}"; do
    if [[ ! -f "$filepath" ]]; then
        missing+=("$filepath")
    fi
done

# Exit if any files are missing
if [[ ${#missing[@]} -gt 0 ]]; then
    echo "Missing file count: ${#missing[@]}"
    echo "Missing files:"
    for filepath in "${missing[@]}"; do
        echo "  - $filepath"
    done
    echo "Error: Some files are missing. Please check the input file list."
    exit 1
else
    echo "File validation: All ${#RAW_FILES[@]} files found."
fi

# Generate the Slurm array string based on the number of files
array_length=$((${#RAW_FILES[@]} - 1))
array="0-${array_length}%${max_parallel}"
echo "Slurm array: $array"

### EXTRACT EXPERIMENT NAME ###
EXP_NAME="${files%.*}"

### AUTOMATIC DIANN RESULTS OUTPUT DIRECTORY ###
CONFIG_NAME="${config%.*}"
OUT_DIR="${OUT_DIR}/search_${EXP_NAME}_${CONFIG_NAME}"
mkdir -p "${OUT_DIR}"
echo "Saving output files to $OUT_DIR"

### Set partition and nodelist arguments (used by both searches)
partition_arg=""
if [[ -n "$partition" ]]; then
    partition_arg="--partition=${partition}"
fi
nodelist_arg=""
if [[ -n "$nodelist" ]]; then
    nodelist_arg="--nodelist=${nodelist}"
fi

### FIRST SEARCH ###
if [ "$skip_first_search" = no ]; then
    echo "first-search"
    sbatch \
        ${partition_arg} \
        ${nodelist_arg} \
        --array="${array}" \
        --cpus-per-task=${cpus_first_search} \
        --mem=${mem_first_search} \
        --time=${time_first_search} \
        --export=ALL,\
DIANN_EXE="${DIANN_EXE}",\
FILELIST_PATH="${input_filelist_path}",\
SEARCH_TYPE="first-search",\
OUT_DIR="${OUT_DIR}",\
SPECLIB="${SPECLIB}",\
FASTA="${FASTA}",\
MASS_ACC=${mass_acc},\
MASS_ACC_MS1=${mass_acc_ms1},\
SCAN_WINDOW=${scan_window},\
MIN_PEP_LEN=${min_pep_len:-7},\
MAX_PEP_LEN=${max_pep_len:-30},\
MIN_PR_MZ=${min_pr_mz:-300},\
MAX_PR_MZ=${max_pr_mz:-1800},\
MIN_FR_MZ=${min_fr_mz:-200},\
MAX_FR_MZ=${max_fr_mz:-1800},\
MIN_PR_CHARGE=${min_pr_charge:-1},\
MAX_PR_CHARGE=${max_pr_charge:-4},\
MISSED_CLEAVAGES=${missed_cleavages:-1},\
CUSTOM_MODS="${custom_mods:-}",\
FULL_UNIMOD=${full_unimod:-no},\
gen_lib=no,\
use_quant=no,\
reanalyse=no,\
threads=${cpus_first_search} \
        --wait \
        "${SUBMIT_DIANN_JOBS}"
else
    echo "skipping first-search"
fi


### SECOND SEARCH ###
if [ "$skip_second_search" = no ]; then
    echo "second-search"
    sbatch \
        ${partition_arg} \
        ${nodelist_arg} \
        --array=0 \
        --cpus-per-task=${cpus_second_search} \
        --mem=${mem_second_search} \
        --time=${time_second_search} \
        --export=ALL,\
DIANN_EXE="${DIANN_EXE}",\
FILELIST_PATH="${input_filelist_path}",\
SEARCH_TYPE="second-search",\
OUT_DIR="${OUT_DIR}",\
SPECLIB="${SPECLIB}",\
FASTA="${FASTA}",\
MASS_ACC=${mass_acc},\
MASS_ACC_MS1=${mass_acc_ms1},\
SCAN_WINDOW=${scan_window},\
MIN_PEP_LEN=${min_pep_len:-7},\
MAX_PEP_LEN=${max_pep_len:-30},\
MIN_PR_MZ=${min_pr_mz:-300},\
MAX_PR_MZ=${max_pr_mz:-1800},\
MIN_FR_MZ=${min_fr_mz:-200},\
MAX_FR_MZ=${max_fr_mz:-1800},\
MIN_PR_CHARGE=${min_pr_charge:-1},\
MAX_PR_CHARGE=${max_pr_charge:-4},\
MISSED_CLEAVAGES=${missed_cleavages:-1},\
CUSTOM_MODS="${custom_mods:-}",\
FULL_UNIMOD=${full_unimod:-no},\
gen_lib=${gen_lib},\
use_quant=${use_quant},\
reanalyse=${reanalyse},\
threads=${cpus_second_search} \
        --wait \
        "${SUBMIT_DIANN_JOBS}"
else
    echo "skipping second-search"
fi

echo "All DIANN jobs submitted."
