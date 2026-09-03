"""Canonical PXD006939 HLA-I bench paths and model prediction directories.

One definition each, so the figures and the materializers cannot drift apart on where the ground truth,
the model predictions, or a materialized table lives. The registered AlphaNovo directory covers every
spectrum of the raw files; the external ``predictions_*`` dirs cover only the GT-labelled spectra, because
the external models were run on ``mgf_labeled/``.
"""

from experiments.immunopeptidomics.shared.deleak import BENCHMARKS

ALPHANOVO = "/fs/pool/pool-mann-borgwardt/alphanovo"
IMMUNO = f"{ALPHANOVO}/immunopeptidomics"
BENCH = f"{IMMUNO}/pxd6939_hla1_bench"

_BENCHMARK = BENCHMARKS["hla1_pxd6939"]
GT_PARQUET = _BENCHMARK.gt
GT_DELEAKED = _BENCHMARK.gt_deleaked
EVAL_DIR = _BENCHMARK.eval_dir
EVAL_DIR_DELEAKED = _BENCHMARK.eval_dir_deleaked

GT_ALLELE_BINDERS_DIR = f"{BENCH}/gt_allele_binders"
GT_ALLELE_BINDERS = f"{BENCH}/gt_allele_binders.parquet"
NOVEL_SPECTRA = f"{BENCH}/novel_unidentified.parquet"
NOVEL_NP_DIR = f"{BENCH}/novel_np"
NOVEL_PREDICTORS = f"{BENCH}/novel_predictors.parquet"
NOVEL_ALL = f"{BENCH}/novel_all.parquet"

MODEL_PRED_DIRS = _BENCHMARK.pred_dirs

# Where each model's predictions on the UNIDENTIFIED spectra live. AlphaNovo was run on the raw files
# directly, so its labelled and unidentified predictions are the same directory; the external models had to be
# re-run (`infer_unidentified.sh`) and land in a separate tree, deliberately not merged into the dirs above
# because those define the labelled-set denominators of every committed eval.
MODEL_NOVEL_PRED_DIRS = {
    "alphanovo": _BENCHMARK.pred_dirs["alphanovo"],
    "instanovoplus": f"{BENCH}/predictions_instanovoplus_unid",
    "casanovo": f"{BENCH}/predictions_casanovo_unid",
    "modanovo": f"{BENCH}/predictions_modanovo_unid",
    "primenovo": f"{BENCH}/predictions_primenovo_unid",
    "rnova": f"{BENCH}/predictions_rnova_unid",
}

MIN_LEN, MAX_LEN = 8, 11  # class-I ligand window the GT is filtered to
