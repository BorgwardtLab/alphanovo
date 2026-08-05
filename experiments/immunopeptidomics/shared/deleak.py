"""Train/test-deleaked ground truth for every immunopeptidomics benchmark.

A large share of each benchmark's ground-truth peptides occurs in the training corpora, so the headline
recall is measured partly on sequences the models were taught. This module writes the complement per
dataset: the ground truth restricted to peptides absent from every training-sequence list on disk, which
is the only subset on which "de novo" means inferred rather than recalled.

Three conventions matter and all three are deliberate:

* **I/L-merged comparison.** ``eval.il`` folds I into L before matching, because the two are isobaric and
  MS cannot separate them. A training peptide differing from a ground-truth peptide only at an I/L position
  is therefore leakage, and exact string matching (what ``scripts/preprocessing/filter_validation_data.py``
  does) misses it.
* **Union of every list.** The benchmark checkpoints do not record their training corpus in their
  hyperparameters, so no single list is provably the right one. The union is a superset of whatever they
  saw, which understates our own numbers rather than flattering them. massiveKB is in the union because it
  is what the external models trained on, so those sequences are leakage for them too.
* **One pass, every dataset.** The lists hold 20M sequences; membership is tested against the union of all
  benchmarks' ground truth at once, then split per dataset, rather than re-reading 20M lines per benchmark.

Deleaking removes peptides, not spectra directly: every spectrum whose ground-truth peptide is leaked
leaves with it.

    uv run python -m experiments.immunopeptidomics.shared.deleak report
    uv run python -m experiments.immunopeptidomics.shared.deleak materialize
    uv run python -m experiments.immunopeptidomics.shared.deleak materialize --dataset hla1_pxd6939
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared import eval as ev

ALPHANOVO = "/fs/pool/pool-mann-borgwardt/alphanovo"
IMMUNO = f"{ALPHANOVO}/immunopeptidomics"

# Peptide sequences the models have seen in training. The exact corpus of each benchmark checkpoint is not
# recorded in its hyperparameters, so the exclusion set is the UNION of every list on disk: a superset of
# whatever was seen, which can only understate our own numbers rather than flatter them. massiveKB is
# included because it is the corpus the external models were trained on, so it is leakage for them too.
TRAINING_SEQUENCE_LISTS = (
    f"{ALPHANOVO}/metaptcm/v0.7/cache/training_sequences_metaptcm_v0.7.txt",
    f"{ALPHANOVO}/metaptcm/v0.8/training_sequences_metaptcm_v0.8.txt",
    f"{ALPHANOVO}/metaptcm/v0.8.1/training_sequences_metaptcm_v0.8.1.txt",
    f"{ALPHANOVO}/metaptcm/v0.7/training_sequences_merged_massivekb_metaptcm.txt",
    f"{ALPHANOVO}/benchmark_suite/suite_20260628/exclusions/training_sequences_massive.txt",
)


# `eq=False` keeps the default identity hash: `pred_dirs` is a dict, so a generated field-wise __hash__
# would raise the moment anything put a Benchmark in a set.
@dataclass(frozen=True, eq=False)
class Benchmark:
    """One de novo benchmark: its ground truth, its model predictions, and where its eval tables land.

    Attributes
    ----------
    hla_class : str
        ``"I"`` or ``"II"``; only used to group the leakage report.
    gt : str
        Ground-truth parquet, one row per search PSM.
    eval_dir : str
        Directory holding ``eval_{model}_*.csv`` for the full ground truth. The deleaked tables go to the
        ``deleaked/`` subdirectory of it, under the same filenames, so a figure switches variant by
        switching one directory instead of rewriting every filename.
    pred_dirs : dict[str, str]
        Model key -> directory of ``*_predictions.csv``. AlphaNovo ran per benchmark while the external
        models were driven from ``external_bench``, so the two do not share a parent.
    """

    hla_class: str
    gt: str
    eval_dir: str
    pred_dirs: dict[str, str]

    @property
    def gt_deleaked(self) -> str:
        """Deleaked ground-truth parquet, alongside the source with a ``_deleaked`` suffix."""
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

BENCHMARKS = {
    "hla1_pxd6939": Benchmark(
        "I",
        f"{_HLA1}/pxd6939_hla1_gt.parquet",
        _HLA1,
        {
            "alphanovo": f"{_HLA1}/predictions",
            "instanovoplus": f"{_HLA1}/predictions_instanovoplus",
            "casanovo": f"{_HLA1}/predictions_casanovo",
            "modanovo": f"{_HLA1}/predictions_modanovo",
            "primenovo": f"{_HLA1}/predictions_primenovo",
            "rnova": f"{_HLA1}/predictions/rnova",
        },
    ),
    "hla2_pxd6939": Benchmark(
        "II",
        f"{IMMUNO}/pxd6939_bench/pxd6939_gt.parquet",
        f"{IMMUNO}/external_bench/pxd6939",
        {"alphanovo": f"{IMMUNO}/pxd6939_bench/predictions"} | _external("pxd6939", _EXTERNAL_II),
    ),
    "hla2_captan": Benchmark(
        "II",
        f"{IMMUNO}/monoallelic_bench/captan_gt.parquet",
        f"{IMMUNO}/external_bench/captan",
        {"alphanovo": f"{IMMUNO}/monoallelic_bench/predictions/captan"} | _external("captan", _EXTERNAL_II),
    ),
    "hla2_abelin": Benchmark(
        "II",
        f"{IMMUNO}/abelin_bench/abelin_gt.parquet",
        f"{IMMUNO}/external_bench/abelin",
        {"alphanovo": f"{IMMUNO}/abelin_bench/predictions"} | _external("abelin", _EXTERNAL_II),
    ),
}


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


def leaked_peptides(gt_peptides: set[str], lists: tuple[str, ...] = TRAINING_SEQUENCE_LISTS) -> set[str]:
    """Which of ``gt_peptides`` occur in any training-sequence list.

    Membership is tested per line rather than by building a set per list: the lists hold up to 4.8M
    sequences each and only the (much smaller) ground-truth intersection is ever needed.

    Parameters
    ----------
    gt_peptides : set[str]
        I/L-merged ground-truth peptides, pooled over every benchmark.
    lists : tuple[str, ...]
        Training-sequence list paths, one sequence per line.

    Returns
    -------
    set[str]
        The subset of ``gt_peptides`` present in at least one list.

    Raises
    ------
    FileNotFoundError
        If a list is missing, rather than silently shrinking the exclusion set.
    """
    hits: set[str] = set()
    for path in lists:
        if not Path(path).exists():
            raise FileNotFoundError(f"training-sequence list missing: {path}")
        before, n = len(hits), 0
        with open(path) as fh:
            for line in fh:
                seq = line.strip()
                if not seq:
                    continue
                n += 1
                merged = ev.il(seq)
                if merged in gt_peptides:
                    hits.add(merged)
        logger.info(f"  {Path(path).name}: {n:,} sequences, {len(hits) - before:,} new leaked")
    return hits


def load_gt(bench: Benchmark) -> pd.DataFrame:
    """Ground truth for one benchmark with an I/L-merged ``pep`` column added."""
    frame = pd.read_parquet(bench.gt)
    frame["pep"] = frame["peptide_unmod"].map(ev.il)
    return frame


def leakage_row(key: str, frame: pd.DataFrame, leaked: set[str]) -> dict[str, float]:
    """Peptide- and spectrum-level leakage for one benchmark.

    Both are reported because they diverge sharply: leaked peptides are the abundant ones, so the fraction
    of affected spectra (what a per-spectrum recall is actually measured over) is well above the fraction
    of affected peptides.
    """
    spectra = frame.drop_duplicates(["rawbase", "scan"])
    peptides = set(frame["pep"])
    hit = peptides & leaked
    n_spec_leaked = int(spectra["pep"].isin(hit).sum())
    return {
        "dataset": key,
        "unique_peptides": len(peptides),
        "peptides_leaked": len(hit),
        "peptide_leak_frac": len(hit) / len(peptides),
        "spectra": len(spectra),
        "spectra_leaked": n_spec_leaked,
        "spectrum_leak_frac": n_spec_leaked / len(spectra),
    }


def _selected(dataset: str | None) -> dict[str, Benchmark]:
    if dataset is None:
        return BENCHMARKS
    if dataset not in BENCHMARKS:
        raise ValueError(f"unknown dataset {dataset!r}; known: {sorted(BENCHMARKS)}")
    return {dataset: BENCHMARKS[dataset]}


def _run(dataset: str | None, *, write: bool) -> pd.DataFrame:
    benches = _selected(dataset)
    frames = {key: load_gt(bench) for key, bench in benches.items()}
    pooled = set().union(*(set(f["pep"]) for f in frames.values()))
    logger.info(f"{len(pooled):,} unique ground-truth peptides pooled over {len(frames)} benchmark(s)")

    leaked = leaked_peptides(pooled)
    logger.info(f"{len(leaked):,}/{len(pooled):,} pooled peptides leaked ({len(leaked) / len(pooled):.2%})")

    report = pd.DataFrame([leakage_row(key, frame, leaked) for key, frame in frames.items()])
    logger.info("\n" + report.to_string(index=False))

    if not write:
        return report
    for key, bench in benches.items():
        frame = frames[key]
        keep = frame[~frame["pep"].isin(leaked)]
        if keep.empty:
            raise ValueError(f"{key}: every ground-truth peptide is leaked; the deleaked set would be empty")
        keep.drop(columns=["pep"]).to_parquet(bench.gt_deleaked, index=False)
        logger.info(f"{key}: wrote {len(keep):,} rows -> {bench.gt_deleaked}")
    return report


@app.command()
def report(dataset: str = typer.Option(None, help="Single benchmark key; omit for all.")) -> None:
    """Print peptide- and spectrum-level leakage per benchmark without writing anything."""
    _run(dataset, write=False)


@app.command()
def materialize(dataset: str = typer.Option(None, help="Single benchmark key; omit for all.")) -> None:
    """Write each benchmark's ground truth restricted to peptides absent from every training list."""
    _run(dataset, write=True)


def model_rawbases(pred_dir: str) -> set[str]:
    """Run names a prediction directory covers, from its ``<rawbase>_predictions.csv`` filenames."""
    return {p.name.removesuffix("_predictions.csv") for p in Path(pred_dir).glob("*_predictions.csv")}


def shared_rawbases(bench: Benchmark) -> set[str]:
    """Runs every model of a benchmark produced predictions for.

    The head-to-head denominator. Models were not all run on the same input set — AlphaNovo ran on the raw
    files directly while the external models ran on the labelled-spectrum MGFs, and some external runs are
    incomplete — so scoring each model over its own runs would credit coverage as accuracy.

    Parameters
    ----------
    bench : Benchmark
        Registry entry whose ``pred_dirs`` are intersected.

    Returns
    -------
    set[str]
        Run names common to every model that has any predictions at all.

    Raises
    ------
    ValueError
        If no model has predictions, or the intersection is empty.
    """
    covered = [r for d in bench.pred_dirs.values() if (r := model_rawbases(d))]
    if not covered:
        raise ValueError(f"no model has predictions under {bench.eval_dir}")
    common = set.intersection(*covered)
    if not common:
        raise ValueError(f"models under {bench.eval_dir} share no run; denominators cannot be made comparable")
    return common


def write_shared_rawbases(key: str) -> str:
    """Persist a benchmark's shared run set beside its eval tables; return the path."""
    bench = BENCHMARKS[key]
    path = Path(bench.eval_dir) / "shared_rawbases.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sorted(shared_rawbases(bench))) + "\n")
    return str(path)


def eval_matrix() -> list[tuple[str, str, str, str, str, str]]:
    """Every (dataset, variant, model, pred_dir, gt, out prefix) the benchmark eval has to cover.

    Both ground-truth variants are included: the full search truth and the deleaked subset. They share a
    matrix because they must be regenerated together — when the ground truth itself changes, a stale
    full-GT table beside a fresh deleaked one is the same silent inconsistency :func:`variant` exists to
    prevent.

    Only models that actually have predictions are returned, so the SLURM array size matches the work that
    exists instead of burning tasks on models a benchmark never ran.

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
                if not model_rawbases(pred_dir):
                    continue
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
        print(f"{dataset}\t{variant_name}\t{model}\t{pred_dir}\t{gt}\t{out_prefix}\t{shared}")
        return
    for i, row in enumerate(rows):
        print(f"{i}\t" + "\t".join(row))


if __name__ == "__main__":
    app()
