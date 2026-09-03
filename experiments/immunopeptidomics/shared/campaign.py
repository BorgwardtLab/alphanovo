"""Which models a binding-predictor campaign should score, derived from the predictions on disk.

The write-side counterpart of :func:`panel_style.models_with_eval`. Every binder / NetMHCpan driver in
this tree used to carry its own literal model list -- six in ``hla_2/binder_recovery.sbatch``, five in
``hla_1/finalize_pxd6939_hla1.sbatch``, six in ``materialize_classI_predictors.py``, seven in
``materialize_nmii_cores.py`` -- and each one pinned a panel to the models that happened to exist the day
it was written. Inference finishing did not widen a single one of them.

:data:`deleak.BENCHMARKS` already knows every benchmark's ground truth, output directory and
model -> predictions directory mapping, so a driver needs no paths of its own. The module doubles as the
shell adapter onto that registry:

    campaign hla2_captan             # one model per line, canonical order, for SLURM_ARRAY_TASK_ID
    campaign hla2_captan --gt        # ground-truth parquet
    campaign hla2_captan --out-dir   # where the benchmark's tables live
    campaign hla2_captan adanovo     # that model's predictions directory

Campaigns publish their aggregate tables through :func:`atomic_io.write_parquet_atomic`; that lives in its
own module because the MHCflurry step runs in an isolated pixi environment with no repo dependencies.
"""

import glob
import sys

from experiments.immunopeptidomics.shared.deleak import BENCHMARKS
from experiments.immunopeptidomics.shared.panel_style import MODEL_ORDER


def pred_dir(dataset: str, model: str) -> str:
    """Directory of ``*_predictions.csv`` for one model on one benchmark."""
    return BENCHMARKS[dataset].pred_dirs[model]


def models_with_predictions(dataset: str) -> list[str]:
    """Registered models of one benchmark that have de novo predictions on disk, in canonical order.

    Ordered by :data:`panel_style.MODEL_ORDER` so that a campaign's array task N and a panel's Nth series
    mean the same model, and so that adding a model to the roster never renumbers the ones before it.

    Parameters
    ----------
    dataset : str
        Benchmark key in :data:`deleak.BENCHMARKS`.

    Returns
    -------
    list[str]
        Model keys whose predictions directory holds at least one ``*_predictions.csv``.
    """
    dirs = BENCHMARKS[dataset].pred_dirs
    return [m for m in MODEL_ORDER if m in dirs and glob.glob(f"{dirs[m]}/*_predictions.csv")]


if __name__ == "__main__":
    _dataset = sys.argv[1]
    _what = sys.argv[2] if len(sys.argv) > 2 else "--models"
    if _what == "--models":
        print("\n".join(models_with_predictions(_dataset)))
    elif _what == "--gt":
        print(BENCHMARKS[_dataset].gt)
    elif _what == "--out-dir":
        print(BENCHMARKS[_dataset].eval_dir)
    else:
        print(pred_dir(_dataset, _what))
