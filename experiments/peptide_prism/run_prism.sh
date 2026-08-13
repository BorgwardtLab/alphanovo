#!/usr/bin/env bash
# Run Peptide-PRISM on one MPNST PEAKS CSV. The heap MUST precede -e because
# the gedi launcher defaults to 16G and the full-genome Aho-Corasick search
# needs more. The FDR-filtered per-PSM output is ``*.pep.csv.gz``.
#
# Usage: run_prism.sh <peaks.csv> <outdir> [extra Prism args...]
# The MPNST contract is fixed here: GRCh38/Ensembl-110, lengths 8-15, and no
# personalized variants or additional protein database.
# No -netmhc: binding is annotated separately. No -rnd: reverse decoys are
# deterministic, which keeps the FDR estimate reproducible.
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

# Peptide-PRISM's bundled script has no model for a peptide length with fewer
# than ten decoys, but still enters the mixture fit. Sparse MPNST length strata
# therefore crash or reuse a previous length's model. The patched resource
# skips those uncontrolled lengths. Classpath prepending avoids modifying the
# shared GEDI jar used by concurrent jobs.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH="${PRISM_FDR_PATCH:-$HERE/prism_fdr_patch}"
[ -f "$PATCH/resources/nonparametric_fit.R" ] || {
  echo "missing FDR patch at $PATCH/resources/nonparametric_fit.R" >&2; exit 1; }
export GEDI_CP_PREPEND="$PATCH${GEDI_CP_PREPEND:+:$GEDI_CP_PREPEND}"

IN="$1"
OUT="$2"
shift 2
CAT="CDS,UTR5,OffFrame,UTR3,Substitution,Frameshift,ncRNA,CDSintoIntron,OtherIntoIntron,Intronic,Intergenic"
mkdir -p "$OUT"
cp "$IN" "$OUT/"
LOCAL="$OUT/$(basename "$IN")"
# -progress writes a line per genomic region: about 1.6 MB of log per run, which is noise
# in an array. Opt back in with PRISM_PROGRESS=1 when watching one run.
progress=()
if [ -n "${PRISM_PROGRESS:-}" ]; then progress=(-progress); fi
"$BIN/gedi" -mem "$XMX" -e Prism \
  -g "$GENOME" -in "$LOCAL" -cat "$CAT" \
  -minlen 8 -maxlen 15 -unidentified -deltaNextStats -D "${progress[@]}" "$@"
