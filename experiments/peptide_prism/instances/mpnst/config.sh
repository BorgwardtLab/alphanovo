#!/usr/bin/env bash
# Fixed analysis choices and workstation paths for the MPNST Peptide-PRISM run.
# Override paths in the environment; the reusable package has no filesystem defaults.

instance_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PRISM_REPO="${PRISM_REPO:-$(cd "$instance_dir/../../../.." && pwd)}"

export PRISM_COHORT="mpnst_holdout"
export PRISM_MIN_LENGTH="8"
export PRISM_MAX_LENGTH="15"
export PRISM_P_LOW="0.5"
export PRISM_P_HIGH="99.5"
export PRISM_Q="0.01"
export PRISM_SPECTRAL_MIN_SCORE="0.0"
export PRISM_SPECTRAL_MAX_FRAGMENT_CHARGE="2"
export PRISM_SPECTRAL_TOLERANCE_PPM="20.0"
export PRISM_SPECTRAL_MAX_PER_GROUP="4000"
export PRISM_SPECTRAL_MIN_MATCHED="3"
export PRISM_CATEGORIES="CDS,UTR5,OffFrame,UTR3,Substitution,Frameshift,ncRNA,CDSintoIntron,OtherIntoIntron,Intronic,Intergenic"
export PRISM_GENOME="h.ens110"
export PRISM_XMX="60G"

export PRISM_PREDICTIONS_DIR="${PRISM_PREDICTIONS_DIR:-/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_no_pxd006939_ptm_holdout/mpnst}"
export PRISM_OUTPUT_DIR="${PRISM_OUTPUT_DIR:-/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism}"
export PRISM_GEDI="${PRISM_GEDI:-/fs/pool/pool-hartout/alphanovo/tools/bin/gedi}"
export PRISM_RLIB="${PRISM_RLIB:-/fs/pool/pool-hartout/alphanovo/tools/Rlib}"
export PRISM_GENOME_DIR="${PRISM_GENOME_DIR:-/fs/pool/pool-hartout/alphanovo/tools/genome}"

export PRISM_PEAKS_DIR="${PRISM_PEAKS_DIR:-$PRISM_OUTPUT_DIR/peaks_csv/$PRISM_COHORT}"
export PRISM_MANIFEST="${PRISM_MANIFEST:-$PRISM_PEAKS_DIR/manifest.tsv}"
export PRISM_RESULTS_DIR="${PRISM_RESULTS_DIR:-$PRISM_PEAKS_DIR/prism_out}"
export PRISM_LOG_DIR="${PRISM_LOG_DIR:-$PRISM_OUTPUT_DIR/logs}"
export PRISM_PEPTIDES_TSV="${PRISM_PEPTIDES_TSV:-$PRISM_OUTPUT_DIR/mpnst_peptides_by_category.tsv}"
export PRISM_SPECTRAL_OUTPUT_DIR="${PRISM_SPECTRAL_OUTPUT_DIR:-$PRISM_OUTPUT_DIR/spectral_agreement}"

export PRISM_JAVA_MODULE="${PRISM_JAVA_MODULE:-jdk/17.0.10}"
export PRISM_R_MODULE="${PRISM_R_MODULE:-R/4.4.1_80xx}"
