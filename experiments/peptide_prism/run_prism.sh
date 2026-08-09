#!/usr/bin/env bash
# Run Peptide-PRISM on one PEAKS CSV. The heap MUST precede -e (the gedi launcher
# default is 16G; a full-genome Aho-Corasick search needs more). Outputs are
# gzipped (*.pep.csv.gz is the FDR-filtered per-PSM table parsed downstream).
#
# Usage: run_prism.sh <peaks.csv> <outdir> <cat> [extra prism args...]
#   A375:   run_prism.sh in.csv out "$A375_CAT"   -maxlen 15 -var a375.normalized.vcf
#   plasma: run_prism.sh in.csv out "$PLASMA_CAT" -maxlen 25
#   smoke:  run_prism.sh in.csv out "$A375_CAT"   -test -maxlen 15
# No -netmhc (binding annotated separately via experiments/hla/predict_binding.py);
# no -rnd (reverse decoys are deterministic -> reproducible FDR).
set -euo pipefail
BIN=/fs/pool/pool-hartout/alphanovo/tools/bin
GENOME="${PRISM_GENOME:-h.ens110}"
XMX="${PRISM_XMX:-60G}"

# gedi needs `java`, and Peptide-PRISM's FDR step shells out to `Rscript` (uniReg
# mixture model + plots). Compute nodes have neither on PATH by default, so load the
# modules. `module` is not a function in a plain `bash script`; source the init first.
export R_LIBS_USER="${PRISM_RLIB:-/fs/pool/pool-hartout/alphanovo/tools/Rlib}"
if ! type module >/dev/null 2>&1; then
  source /etc/profile.d/modules.sh 2>/dev/null \
    || source /mpcdf/soft/SLE_15/packages/x86_64/Modules/5.4.0/init/bash 2>/dev/null || true
fi
command -v java >/dev/null 2>&1 || module load "${PRISM_JAVA_MODULE:-jdk/17.0.10}" 2>/dev/null || true
command -v Rscript >/dev/null 2>&1 || module load "${PRISM_R_MODULE:-R/4.4.1_80xx}" 2>/dev/null || true
command -v java >/dev/null 2>&1 || { echo "java not available; load a JDK 11+ module" >&2; exit 1; }
command -v Rscript >/dev/null 2>&1 || { echo "Rscript not available; PRISM FDR step would fail" >&2; exit 1; }

# Peptide-PRISM's bundled resources/nonparametric_fit.R dies with "object 'pFitted' not
# found" on any peptide length that has targets but fewer than ten decoys, and on later
# lengths silently reuses the previous length's reference model. Both are certain once
# -extra searches an antibody repertoire, because the Extra stratum draws almost no
# reverse decoys. Prepending the patched copy on the classpath shadows the jar's version
# without modifying the jar, so a concurrently running job is unaffected.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH="${PRISM_FDR_PATCH:-$HERE/prism_fdr_patch}"
[ -f "$PATCH/resources/nonparametric_fit.R" ] || {
  echo "missing FDR patch at $PATCH/resources/nonparametric_fit.R" >&2; exit 1; }
export GEDI_CP_PREPEND="$PATCH${GEDI_CP_PREPEND:+:$GEDI_CP_PREPEND}"

IN="$1"
OUT="$2"
CAT="$3"
shift 3
mkdir -p "$OUT"
cp "$IN" "$OUT/"
LOCAL="$OUT/$(basename "$IN")"
# -progress writes a line per genomic region: about 1.6 MB of log per run, which is noise
# in an array of eighteen. Opt back in with PRISM_PROGRESS=1 when watching a single run.
progress=()
if [ -n "${PRISM_PROGRESS:-}" ]; then progress=(-progress); fi
"$BIN/gedi" -mem "$XMX" -e Prism \
  -g "$GENOME" -in "$LOCAL" -cat "$CAT" \
  -minlen 8 -unidentified -deltaNextStats -D "${progress[@]}" "$@"
