"""PXD006939 benchmark registry and source-managed ground-truth variants.

The strict MetaPTCM v0.8.3 peptide-hash holdout is an existing dataset. Build its
reference parquets with ``PXD006939.build_gt build-deleaked``; ``materialize``
validates those outputs without selecting a new holdout or overwriting them.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.atomic_io import write_text_atomic
from experiments.immunopeptidomics.shared.input_evidence import load_cohort

ALPHANOVO = "/fs/pool/pool-mann-borgwardt/alphanovo"
IMMUNO = f"{ALPHANOVO}/immunopeptidomics"


# `eq=False` keeps the default identity hash: `pred_dirs` is a dict, so a generated field-wise __hash__
# would raise the moment anything put a Benchmark in a set.
@dataclass(frozen=True, eq=False)
class Benchmark:
    """One de novo benchmark: its ground truth, predictions, and evaluation outputs.

    Attributes
    ----------
    hla_class : str
        ``"I"`` or ``"II"``.
    gt : str
        Complete ground-truth parquet, one row per search PSM.
    eval_dir : str
        Directory holding ``eval_{model}_*.csv`` for the full ground truth. Deleaked tables go to its
        ``deleaked/`` subdirectory under the same filenames.
    pred_dirs : dict[str, str]
        Model key to directory of ``*_predictions.csv`` files.
    heldout_source : str or None
        Source HDF directory for the existing construction-time holdout.
        :func:`materialize` validates and preserves its derived parquet.
    heldout_rows : int or None
        Expected rows in a source-managed heldout parquet.
    unavailable_models : dict[str, str]
        Explicit reasons for registered models without prediction outputs.
    """

    hla_class: str
    gt: str
    eval_dir: str
    pred_dirs: dict[str, str]
    heldout_source: str | None = None
    heldout_rows: int | None = None
    cohort_path: str = ""
    alphabet_contracts: dict[str, str] = field(default_factory=dict)
    unavailable_models: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the source-managed heldout contract."""
        if (self.heldout_source is None) != (self.heldout_rows is None):
            raise ValueError("heldout_source and heldout_rows must either both be set or both be omitted")
        if not self.cohort_path:
            object.__setattr__(self, "cohort_path", f"{self.eval_dir}/input_cohort.json")

    def alphabet_contract(self, model: str) -> str | None:
        """Select the saved alphabet without inferring model identity from paths.

        Parameters
        ----------
        model : str
            Explicit registered model key.

        Returns
        -------
        str or None
            Configured saved alphabet path for AlphaNovo, or None for external
            adapters. Selection supplies the vocabulary used to interpret native IDs.

        Raises
        ------
        ValueError
            If AlphaNovo lacks an explicit contract, or an external model is
            incorrectly assigned an AlphaNovo alphabet.
        """
        if model == "alphanovo":
            contract = self.alphabet_contracts.get(model)
            if not contract:
                raise ValueError("AlphaNovo requires alphabet_contracts.alphanovo in HLA_CAMPAIGN_CONFIG")
            return contract
        if model in self.alphabet_contracts:
            raise ValueError(f"{model}: only native AlphaNovo predictions accept an alphabet contract")
        return None

    @property
    def gt_deleaked(self) -> str:
        """Canonical deleaked ground-truth parquet beside the complete source parquet."""
        return str(Path(self.gt).with_name(f"{Path(self.gt).stem}_deleaked.parquet"))

    @property
    def eval_dir_deleaked(self) -> str:
        """Directory for the eval tables computed on the deleaked ground truth."""
        return f"{self.eval_dir}/deleaked"


def _external(dataset: str, models: tuple[str, ...]) -> dict[str, str]:
    """Prediction dirs for the externally-run models of one benchmark."""
    return {m: f"{IMMUNO}/external_bench/{dataset}/predictions/{m}" for m in models}


_HLA1 = f"{IMMUNO}/pxd6939_hla1_bench"
_EXTERNAL_II = ("casanovo", "instanovo", "instanovoplus", "modanovo", "primenovo", "rnova")
# Registered comparisons retain an explicit frozen cohort regardless of inference availability.
_ADDED_BASELINES = ("adanovo", "contranovo", "refinenovo", "helixnovo", "helixnovo2")

# Historical prediction location, not evidence of checkpoint identity, input parity, or independence.
# Regeneration uses an explicitly configured native alphabet and frozen spectrum-level input cohort.
_ALPHANOVO_PXD = "predictions_alphanovo_joint_bidirectional"

BENCHMARKS = {
    "hla1_pxd6939": Benchmark(
        "I",
        f"{_HLA1}/pxd6939_hla1_gt.parquet",
        _HLA1,
        {
            "alphanovo": f"{_HLA1}/{_ALPHANOVO_PXD}",
            "instanovoplus": f"{_HLA1}/predictions_instanovoplus",
            # Base InstaNovo was always run here alongside InstaNovo+ -- both come out of the same
            # `instanovo/grp*.csv` -- but only the plus columns were ever adapted, so the model was
            # missing from every HLA-I panel while its raw output sat on disk. Covers all 31 runs.
            "instanovo": f"{_HLA1}/predictions_instanovo",
            "casanovo": f"{_HLA1}/predictions_casanovo",
            "modanovo": f"{_HLA1}/predictions_modanovo",
            "primenovo": f"{_HLA1}/predictions_primenovo",
            "rnova": f"{_HLA1}/predictions/rnova",
            **{model: f"{_HLA1}/predictions_{model}" for model in _ADDED_BASELINES},
        },
        heldout_source=f"{ALPHANOVO}/figure_data/hla/PXD006939_deleaked",
        heldout_rows=94_523,
    ),
    "hla2_pxd6939": Benchmark(
        "II",
        f"{IMMUNO}/pxd6939_bench/pxd6939_gt.parquet",
        f"{IMMUNO}/external_bench/pxd6939",
        {"alphanovo": f"{IMMUNO}/pxd6939_bench/{_ALPHANOVO_PXD}"}
        | _external("pxd6939", (*_EXTERNAL_II, *_ADDED_BASELINES)),
        heldout_source=f"{ALPHANOVO}/figure_data/hla/PXD006939_deleaked",
        heldout_rows=47_261,
    ),
}


def _configured_benchmarks() -> dict[str, Benchmark]:
    """Opt into a fresh campaign; configured paths never fall back to stale prediction outputs."""
    path = os.environ.get("HLA_CAMPAIGN_CONFIG")
    if not path:
        return BENCHMARKS
    config = json.loads(Path(path).read_text())
    if not isinstance(config, dict) or not config:
        raise ValueError("HLA_CAMPAIGN_CONFIG must be a nonempty dataset mapping")
    result = {}
    for key, entry in config.items():
        original = BENCHMARKS[key]
        required = {"gt", "eval_dir", "pred_dirs", "cohort_path"}
        unavailable = entry.get("unavailable_models", {})
        if (
            not required <= entry.keys()
            or not isinstance(entry["pred_dirs"], dict)
            or not isinstance(unavailable, dict)
            or any(not isinstance(reason, str) or not reason.strip() for reason in unavailable.values())
            or set(entry["pred_dirs"]) & set(unavailable)
            or set(entry["pred_dirs"]) | set(unavailable) != set(original.pred_dirs)
        ):
            raise ValueError(
                f"{key}: configure GT, eval_dir, cohort_path and every registered model exactly once "
                "as a prediction directory or an explicit nonempty unavailable reason"
            )
        result[key] = Benchmark(
            original.hla_class,
            entry["gt"],
            entry["eval_dir"],
            entry["pred_dirs"],
            original.heldout_source,
            original.heldout_rows,
            entry["cohort_path"],
            alphabet_contracts=entry.get("alphabet_contracts", {}),
            unavailable_models=unavailable,
        )
    return result


BENCHMARKS = _configured_benchmarks()


def variant(dataset: str, *, deleaked: bool) -> tuple[str, str, str]:
    """Ground truth, eval-table directory and output-name suffix for one benchmark variant.

    The three move together on purpose. Pairing a deleaked ground truth with full-ground-truth eval tables
    (or overwriting the full-GT figure with a deleaked one) is a silent inconsistency no reader could spot,
    so every figure derives all three from this one call rather than from three separate flags.

    Parameters
    ----------
    dataset : str
        Benchmark key in :data:`BENCHMARKS`.
    deleaked : bool
        Whether to select the train/test-deleaked variant.

    Returns
    -------
    tuple[str, str, str]
        ``(gt_parquet, eval_dir, name_suffix)``; the suffix is ``""`` for the full ground truth.

    Example
    -------
    >>> from experiments.immunopeptidomics.shared.deleak import variant
    >>> _, _, suffix = variant("hla1_pxd6939", deleaked=True)
    >>> suffix
    '_deleaked'
    """
    bench = BENCHMARKS[dataset]
    if deleaked:
        return bench.gt_deleaked, bench.eval_dir_deleaked, "_deleaked"
    return bench.gt, bench.eval_dir, ""


app = typer.Typer(add_completion=False, help=__doc__)


def _selected(dataset: str | None) -> dict[str, Benchmark]:
    if dataset is None:
        return BENCHMARKS
    if dataset not in BENCHMARKS:
        raise ValueError(f"unknown dataset {dataset!r}; known: {sorted(BENCHMARKS)}")
    return {dataset: BENCHMARKS[dataset]}


@app.command()
def materialize(dataset: str = typer.Option(None, help="Single benchmark key; omit for both classes.")) -> None:
    """Validate the existing PXD006939 holdout parquets without rewriting them."""
    for key, bench in _selected(dataset).items():
        if bench.heldout_source is None:
            raise ValueError(f"{key}: a source-managed PXD006939 holdout is required")

        output = Path(bench.gt_deleaked)
        if not Path(bench.heldout_source).is_dir():
            raise FileNotFoundError(f"{key}: heldout source directory missing: {bench.heldout_source}")
        if not output.is_file():
            raise FileNotFoundError(
                f"{key}: source-managed heldout parquet missing: {output}; run PXD006939.build_gt build-deleaked"
            )
        actual_rows = len(pd.read_parquet(output, columns=["scan"]))
        if actual_rows != bench.heldout_rows:
            raise ValueError(
                f"{key}: source-managed heldout parquet has {actual_rows:,} rows, expected "
                f"{bench.heldout_rows:,}; run PXD006939.build_gt build-deleaked"
            )
        logger.info(f"{key}: preserved {actual_rows:,}-row heldout parquet built from {bench.heldout_source}")


def model_rawbases(pred_dir: str) -> set[str]:
    """Run names a prediction directory covers, from its ``<rawbase>_predictions.csv`` filenames."""
    return {p.name.removesuffix("_predictions.csv") for p in Path(pred_dir).glob("*_predictions.csv")}


def shared_rawbases(bench: Benchmark) -> set[str]:
    """Return the frozen declared cohort, never an intersection of prediction availability.

    The historical function name is retained for its existing figure callers. Absence of the
    versioned cohort manifest is an error, not permission to rediscover a smaller population.
    """
    return set(load_cohort(bench.cohort_path)["runs"])


def write_shared_rawbases(key: str) -> str:
    """Persist a benchmark's shared run set beside its eval tables; return the path."""
    bench = BENCHMARKS[key]
    path = Path(bench.eval_dir) / "shared_rawbases.txt"
    runs = shared_rawbases(bench)
    if path.exists():
        if set(path.read_text().split()) != runs:
            raise ValueError(f"existing run declaration differs from frozen cohort: {path}")
    else:
        write_text_atomic("\n".join(sorted(runs)) + "\n", path)
    return str(path)


def eval_matrix() -> list[tuple[str, str, str, str, str, str]]:
    """Every (dataset, variant, model, pred_dir, gt, out prefix) the benchmark eval has to cover.

    Both ground-truth variants are included: the full search truth and the deleaked subset. They share a
    matrix because they must be regenerated together — when the ground truth itself changes, a stale
    full-GT table beside a fresh deleaked one is the same silent inconsistency :func:`variant` exists to
    prevent.

    Every registered model is included. Missing predictions are a failed campaign, not an implicit
    instruction to narrow the comparison roster.

    Returns
    -------
    list[tuple[str, str, str, str, str, str]]
        Rows of ``(dataset, variant, model, pred_dir, gt, out_prefix)`` in registry order, full variant
        before deleaked for each dataset.
    """
    rows = []
    for key, bench in BENCHMARKS.items():
        for deleaked in (False, True):
            gt, eval_dir, suffix = variant(key, deleaked=deleaked)
            for model, pred_dir in bench.pred_dirs.items():
                rows.append((key, suffix.lstrip("_") or "full", model, pred_dir, gt, f"{eval_dir}/eval_{model}"))
    return rows


@app.command()
def plan(
    index: int = typer.Option(-1, help="Print only this row, as tab-separated fields, for a SLURM array task."),
    *,
    count: bool = typer.Option(default=False, help="Print the number of rows and exit."),
) -> None:
    """List the eval matrix, or one row of it, so the array job and the registry cannot drift."""
    rows = eval_matrix()
    if count:
        print(len(rows))
        return
    if index >= 0:
        dataset, variant_name, model, pred_dir, gt, out_prefix = rows[index]
        Path(out_prefix).parent.mkdir(parents=True, exist_ok=True)
        shared = write_shared_rawbases(dataset)
        print(
            f"{dataset}\t{variant_name}\t{model}\t{pred_dir}\t{gt}\t{out_prefix}\t{shared}\t{BENCHMARKS[dataset].cohort_path}"
        )
        return
    for i, row in enumerate(rows):
        print(f"{i}\t" + "\t".join(row))


if __name__ == "__main__":
    app()
