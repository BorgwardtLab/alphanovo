"""Canonical PXD006939 HLA-I bench paths and model prediction directories.

One definition each, so the figures and the materializers cannot drift apart on where the ground truth,
the model predictions, or a materialized table lives. ``predictions/`` (AlphaNovo) covers every spectrum of
the raw files; the external ``predictions_*`` dirs cover only the GT-labelled spectra, because the external
models were run on ``mgf_labeled/``.
"""

ALPHANOVO = "/fs/pool/pool-mann-borgwardt/alphanovo"
IMMUNO = f"{ALPHANOVO}/immunopeptidomics"
BENCH = f"{IMMUNO}/pxd6939_hla1_bench"
GT_PARQUET = f"{BENCH}/pxd6939_hla1_gt.parquet"
GT_DELEAKED = f"{BENCH}/pxd6939_hla1_gt_deleaked.parquet"

# Peptide sequences AlphaNovo has seen in training. The exact training corpus of the benchmark checkpoint is
# not recorded in its hyperparameters, so the exclusion set is the UNION of every list on disk: a superset of
# whatever it saw, which can only understate our own numbers rather than flatter them. massiveKB is included
# because it is the corpus the external models were trained on, so it is leakage for them too.
TRAINING_SEQUENCE_LISTS = (
    f"{ALPHANOVO}/metaptcm/v0.7/cache/training_sequences_metaptcm_v0.7.txt",
    f"{ALPHANOVO}/metaptcm/v0.8/training_sequences_metaptcm_v0.8.txt",
    f"{ALPHANOVO}/metaptcm/v0.8.1/training_sequences_metaptcm_v0.8.1.txt",
    f"{ALPHANOVO}/metaptcm/v0.7/training_sequences_merged_massivekb_metaptcm.txt",
    f"{ALPHANOVO}/benchmark_suite/suite_20260628/exclusions/training_sequences_massive.txt",
)

GT_ALLELE_BINDERS_DIR = f"{BENCH}/gt_allele_binders"
GT_ALLELE_BINDERS = f"{BENCH}/gt_allele_binders.parquet"
NOVEL_SPECTRA = f"{BENCH}/novel_unidentified.parquet"
NOVEL_NP_DIR = f"{BENCH}/novel_np"
NOVEL_PREDICTORS = f"{BENCH}/novel_predictors.parquet"
NOVEL_ALL = f"{BENCH}/novel_all.parquet"

MODEL_PRED_DIRS = {
    "alphanovo": f"{BENCH}/predictions",
    "instanovoplus": f"{BENCH}/predictions_instanovoplus",
    "casanovo": f"{BENCH}/predictions_casanovo",
    "modanovo": f"{BENCH}/predictions_modanovo",
    "primenovo": f"{BENCH}/predictions_primenovo",
    "rnova": f"{BENCH}/predictions/rnova",
}

# Where each model's predictions on the UNIDENTIFIED spectra live. AlphaNovo was run on the raw files
# directly, so its labelled and unidentified predictions are the same directory; the external models had to be
# re-run (`infer_unidentified.sh`) and land in a separate tree, deliberately not merged into the dirs above
# because those define the labelled-set denominators of every committed eval.
MODEL_NOVEL_PRED_DIRS = {
    "alphanovo": f"{BENCH}/predictions",
    "instanovoplus": f"{BENCH}/predictions_instanovoplus_unid",
    "casanovo": f"{BENCH}/predictions_casanovo_unid",
    "modanovo": f"{BENCH}/predictions_modanovo_unid",
    "primenovo": f"{BENCH}/predictions_primenovo_unid",
    "rnova": f"{BENCH}/predictions_rnova_unid",
}

MIN_LEN, MAX_LEN = 8, 11  # class-I ligand window the GT is filtered to
