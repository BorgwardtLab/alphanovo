"""Canonical PXD006939 HLA-I bench paths and model prediction directories.

The active campaign supplies the reference and model prediction directories.
Declared input inventories, not historical directory names, identify the supplied spectra.
Auxiliary binding annotations may be selected explicitly for that campaign.
"""

import os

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
GT_ALLELE_BINDERS = os.environ.get("HLA_GT_ALLELE_BINDERS", f"{BENCH}/gt_allele_binders.parquet")

MODEL_PRED_DIRS = _BENCHMARK.pred_dirs

MIN_LEN, MAX_LEN = 8, 11  # class-I ligand window the GT is filtered to
