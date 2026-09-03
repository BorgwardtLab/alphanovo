#!/bin/bash
# Run the external de novo models over PXD006939 HLA-I spectra they have never seen.
#
# Why this script exists: the original HLA-I external runs were submitted ad hoc with `sbatch --export=...`
# and left no driver behind, so the exact env had to be reconstructed from logs. This is that driver.
#
# Two populations, same machinery, selected by $SET:
#
#   unidentified  the 1,154,277 spectra of the 31 SEARCHED raw files that MSFragger left unidentified.
#                 The externals only ever saw `mgf_labeled/` (645,191 GT-labelled spectra), so without this
#                 "what does de novo add beyond the search engine" cannot be compared across models.
#   unsearched    all 783,792 spectra of the 20 raw files that were never searched at all (CD165 loading
#                 series, UWB1289 ctrl/IFN-gamma, JY LC1). AlphaNovo was run on all 51 HDFs and the externals
#                 on 31, so this is purely about input-coverage parity. These raws have NO ground truth, so
#                 they can never enter a recall, precision or beyond-the-search number -- the search never
#                 looked at them, so nothing there was "missed".
#
# Outputs go to a FRESH work dir per set: every inference script resume-guards on `[ ! -s <output> ]`, so
# pointing them at an existing tree would silently skip every task.
#
# Resource shape follows the cluster CoC: single-GPU array jobs on p.hpcl91, concurrency capped so at most 8
# GPUs of mine run at once (limit is 10 for jobs under 8h), each task well inside its time limit. InstaNovo+
# sets the pace at ~33k spectra/GPU-h; everything else is 20-30x faster.
#
# RNovA is deliberately NOT included: a six-step pipeline with decoy generation whose labelled-set run needed
# eight submissions over four days, and it contributes the fewest peptides of any model. Run
# `hla_2/rnova.sbatch` against the chosen $WORK separately if it is wanted.
#
#   SET=unidentified bash experiments/immunopeptidomics/hla_1/infer_external.sh
#   SET=unsearched   bash experiments/immunopeptidomics/hla_1/infer_external.sh
#
# AFTER_JOBS holds the new arrays behind an already-running campaign so the GPU cap is never exceeded, e.g.
#   AFTER_JOBS=5407138:5407139 SET=unsearched bash .../infer_external.sh
set -euo pipefail

SET="${SET:-unidentified}"
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench
case "$SET" in
  unidentified) MGF_NAME=mgf_unidentified; WORK_NAME=unid ;;
  unsearched)   MGF_NAME=mgf_unsearched;   WORK_NAME=unsearched ;;
  *) echo "SET must be 'unidentified' or 'unsearched', got '$SET'" >&2; exit 1 ;;
esac

export REPO="${REPO:-$(git rev-parse --show-toplevel)}"
export MGF_DIR="$BENCH/$MGF_NAME"
export WORK="$BENCH/$WORK_NAME"
export CAS_CKPT=/fs/pool/pool-hartout/.cache/casanovo/casanovo_orbitrap_v5-2-0.ckpt
MOD_MGF_DIR="${MGF_DIR}_mod"
HLA1=experiments/immunopeptidomics/hla_1
HLA2=experiments/immunopeptidomics/hla_2

n_mgf=$(ls "$MGF_DIR"/*.mgf 2>/dev/null | wc -l)
[ "$n_mgf" -gt 0 ] || { echo "no MGFs in $MGF_DIR -- run the matching export_*_mgf.sbatch first" >&2; exit 1; }
last=$((n_mgf - 1))  # one MGF per array task, so the array indexes files directly
mkdir -p "$WORK" logs
echo "$SET: $n_mgf MGFs -> $WORK"

dep_filter=""
dep_gpu=""
if [ -n "${AFTER_JOBS:-}" ]; then
  dep_gpu="--dependency=afterany:${AFTER_JOBS}"
  echo "holding GPU arrays behind ${AFTER_JOBS}"
fi

# Modanovo segfaults on spectra that are empty after its preprocessing. That cost nothing on labelled spectra;
# these unlabelled populations are exactly the sparse case the filter was written for. It also cannot run on a
# MIG slice at all (SIGFPE in setup), so its sbatch pins a full-card H100 -- see infer_modanovo_a375.sbatch.
mod_filter=$(sbatch --parsable -J "${SET}filt" -p p.hpcl94c -c 4 --mem=8G -t 02:00:00 \
  -o "logs/${SET}filt_%j.out" --wrap "cd $REPO && uv run python -m experiments.immunopeptidomics.hla_1.filter_mgf_min_peaks \
    --in-dir $MGF_DIR --out-dir $MOD_MGF_DIR --min-peaks 5")
echo "modanovo mgf filter: $mod_filter"

# Casanovo + InstaNovo/InstaNovo+ share one task; InstaNovo+ dominates the runtime.
ci=$(sbatch --parsable -p p.hpcl91 --array=0-${last}%8 $dep_gpu \
  -o "logs/${SET}_ci_%A_%a.out" --export=ALL "$HLA2/infer.sbatch")
echo "casanovo + instanovo+: $ci"

# Held behind the Casanovo/InstaNovo array so at most 8 of my GPUs are ever busy.
pn=$(sbatch --parsable -p p.hpcl91 --array=0-${last}%4 --dependency=afterany:"$ci" \
  -o "logs/${SET}_pn_%A_%a.out" --export=ALL "$HLA2/infer_primenovo.sbatch")
echo "pi-primenovo: $pn"

mod=$(sbatch --parsable -p p.hpcl91 --array=0-${last}%4 --dependency="afterany:$ci,afterok:$mod_filter" \
  -o "logs/${SET}_mod_%A_%a.out" --export=ALL,MGF_DIR="$MOD_MGF_DIR" "$HLA1/infer_modanovo_a375.sbatch")
echo "modanovo: $mod"

echo
echo "outputs -> $WORK/{casanovo,instanovo,modanovo,primenovo}"
echo "next: sbatch --dependency=afterany:$pn,afterany:$mod --export=ALL,SET=$SET $HLA1/finalize_external.sbatch"
