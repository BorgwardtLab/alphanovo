"""Ground-truth variants for the immunopeptidomics benchmarks.

Every benchmark has a full search-truth parquet and a ``_deleaked`` variant, but the source of the latter
is dataset-specific:

* PXD006939-I/II use the strict 10% MetaPTCM v0.8.3 peptide-hash holdout. Its HDFs exclude both peptides
  present in training and spectra assigned another training label. ``PXD006939.build_gt build-deleaked``
  materializes those two parquets; this module will not overwrite them with a post-hoc filter.
* CAPTAn and Abelin lack a construction-time holdout. Their variants remain the I/L-merged complement of
  every training-sequence list on disk, including massiveKB for the external models.

The post-hoc filter uses the union of every list because the older benchmark checkpoints do not record
their exact training corpus. Membership is tested against all selected benchmarks in one pass rather than
re-reading roughly 20 million lines per dataset.

    uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build-deleaked
    uv run python -m experiments.immunopeptidomics.shared.deleak report
    uv run python -m experiments.immunopeptidomics.shared.deleak materialize
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared import eval as ev
from experiments.immunopeptidomics.shared.atomic_io import write_text_atomic

ALPHANOVO = "/fs/pool/pool-mann-borgwardt/alphanovo"
IMMUNO = f"{ALPHANOVO}/immunopeptidomics"
PXD006939_REFERENCE_FASTA = f"{IMMUNO}/searches/pxd006939_repro/db/chong2018_uniprot_sp_isoforms_plus_contam.fasta"
PXD006939_PER_RUN_FASTA_ROOT = f"{IMMUNO}/pxd006939_alphanovo_per_run_fasta"

# Peptide sequences used for post-hoc deleaking of benchmarks without a construction-time holdout. The
# exact corpus of each older checkpoint is not recorded, so the exclusion set is the union of every list
# on disk. massiveKB is included because it is what the external models were trained on.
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
    """One de novo benchmark: its ground truth, predictions, and evaluation outputs.

    Attributes
    ----------
    hla_class : str
        ``"I"`` or ``"II"``; only used to group the leakage report.
    gt : str
        Complete ground-truth parquet, one row per search PSM.
    eval_dir : str
        Directory holding ``eval_{model}_*.csv`` for the full ground truth. Deleaked tables go to its
        ``deleaked/`` subdirectory under the same filenames.
    pred_dirs : dict[str, str]
        Model key to directory of ``*_predictions.csv`` files.
    heldout_source : str or None
        Source HDF directory when the deleaked parquet comes from a construction-time holdout. When set,
        :func:`materialize` validates and preserves that parquet instead of applying the training-list
        filter.
    heldout_rows : int or None
        Expected rows in a source-managed heldout parquet.
    """

    hla_class: str
    gt: str
    eval_dir: str
    pred_dirs: dict[str, str]
    heldout_source: str | None = None
    heldout_rows: int | None = None

    def __post_init__(self) -> None:
        """Validate the source-managed heldout contract."""
        if (self.heldout_source is None) != (self.heldout_rows is None):
            raise ValueError("heldout_source and heldout_rows must either both be set or both be omitted")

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
# Species-benchmark baselines that had never been run on any HLA data. Now complete on all four HLA
# benchmarks: 31 + 39 + 193 + 218 runs each, 2,405 model-run units in total.
#
# A model joins this tuple ONLY once its inference campaign covers every run of the benchmarks it is
# registered for. Registering one mid-flight silently shrinks the shared denominator for every other
# model too -- see shared_rawbases -- and at 2 of 31 runs it would rescore the whole benchmark on 2.
_ADDED_BASELINES = ("adanovo", "contranovo", "refinenovo", "helixnovo", "helixnovo2")

# The PXD006939 AlphaNovo arm is the joint bidirectional decoder
# (`joint_bidirectional_epoch08.ckpt`), decoded constrained at beam 10 from the pinned checkout
# `suite_20260628/src/alphanovo_jbd_3b9fc6a4f` @ 3b9fc6a4f -- the same checkpoint, commit and
# inference contract every species cell uses, so an HLA number and a species number describe one
# decoder. One entry, not two: scoring the same predictions under both "alphanovo" and a variant key
# would spend eval rows on a duplicate and put the model into its own shared-run intersection twice.
#
# It covers all 51 HLA-I and all 40 HLA-II runs, supersets of both shared denominators (31 / 39), so
# the promotion left every other model's numbers untouched.
#
# Why it replaces the PXD006939-PTM-holdout arm: scored against the same MSFragger ground truth with
# the same eval code, it wins on every metric of both classes with no per-sample regression in either
# (23 of 23 samples improve). Peptide exact recall +0.40pp class I (0.9711 -> 0.9751 over 889,927
# labelled spectra) and +1.45pp class II (0.9507 -> 0.9652 over 444,242). The gain grows with peptide
# length -- class I +0.37pp at <=12 rising to +2.91pp at 22-25, class II +0.68pp to +2.56pp -- which
# is where a unidirectional decode accumulates error, so the improvement tracks the architecture
# rather than the corpus. Tables under `results/hla_jbd_comparison_20260826/`.
#
# Class II emits 23,448 FEWER novel peptides (440,825 -> 417,377) while search recovery rises
# (0.8919 -> 0.9071): fewer predictions land off the search space, so the augmented-FASTA bundle it
# feeds gets fewer, better candidate entries.
#
# Superseded arms keep their predictions: the PTM-holdout set at `<bench>/predictions_alphanovo_
# no_pxd006939_ptm_holdout`, the metaPTCM v0.8.3 set at `<bench>/predictions_alphanovo_mleb_05396`,
# and the 67-token `multislope_fragann_comp02_peptdeep_2pp` set at `<bench>/predictions` with eval
# tables under `<eval_dir>/incumbent_2pp_beam5_20260806/`. The 2pp set cannot be re-scored at all:
# Alphabet() is built from repo constants, 135 tokens against that checkpoint's 67.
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
    "hla2_captan": Benchmark(
        "II",
        f"{IMMUNO}/monoallelic_bench/captan_gt.parquet",
        f"{IMMUNO}/external_bench/captan",
        {"alphanovo": f"{IMMUNO}/monoallelic_bench/predictions/captan"}
        | _external("captan", (*_EXTERNAL_II, *_ADDED_BASELINES)),
    ),
    "hla2_abelin": Benchmark(
        "II",
        f"{IMMUNO}/abelin_bench/abelin_gt.parquet",
        f"{IMMUNO}/external_bench/abelin",
        {"alphanovo": f"{IMMUNO}/abelin_bench/predictions"} | _external("abelin", (*_EXTERNAL_II, *_ADDED_BASELINES)),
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


def leakage_row(key: str, frame: pd.DataFrame, leaked: set[str]) -> dict[str, str | float]:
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


def _training_list_targets(benches: dict[str, Benchmark]) -> dict[str, Benchmark]:
    """Validate source-managed variants and return only post-hoc materialization targets."""
    targets = {}
    for key, bench in benches.items():
        if bench.heldout_source is None:
            targets[key] = bench
            continue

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
    return targets


def _run(dataset: str | None, *, write: bool) -> pd.DataFrame:
    benches = _selected(dataset)
    if write:
        benches = _training_list_targets(benches)
        if not benches:
            return pd.DataFrame()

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
    """Write post-hoc variants while preserving source-managed PXD006939 holdouts."""
    _run(dataset, write=True)


def model_rawbases(pred_dir: str) -> set[str]:
    """Run names a prediction directory covers, from its ``<rawbase>_predictions.csv`` filenames."""
    return {p.name.removesuffix("_predictions.csv") for p in Path(pred_dir).glob("*_predictions.csv")}


def shared_rawbases(bench: Benchmark) -> set[str]:
    """Runs every model of a benchmark produced predictions for.

    The head-to-head denominator. Models were not all run on the same input set — AlphaNovo ran on the raw
    files directly while the external models ran on the labelled-spectrum MGFs, and some external runs are
    incomplete — so scoring each model over its own runs would credit coverage as accuracy.

    Partial coverage is normal here and cannot be an error: AlphaNovo covers 51 PXD006939-I runs against
    the externals' 31, and Modanovo covers 164 of CAPTAn's 199. It is dangerous only when a model is
    mid-flight, because the intersection then silently shrinks the denominator of every other model too —
    registering a model with 2 of 31 runs would rescore the whole benchmark on 2 runs. There is no
    invariant separating "legitimately partial" from "still running", so this logs which models bind the
    intersection and by how much, and the caller is responsible for registering a model only once its
    inference campaign has finished.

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
    coverage = {name: model_rawbases(path) for name, path in bench.pred_dirs.items()}
    covered = [runs for runs in coverage.values() if runs]
    if not covered:
        raise ValueError(f"no model has predictions under {bench.eval_dir}")
    common = set.intersection(*covered)
    if not common:
        raise ValueError(f"models under {bench.eval_dir} share no run; denominators cannot be made comparable")
    tally = ", ".join(f"{name}={len(runs)}" for name, runs in sorted(coverage.items()))
    logger.info(f"{bench.eval_dir}: shared denominator {len(common)} runs ({tally})")
    for name, runs in sorted(coverage.items()):
        others = [other for key, other in coverage.items() if other and key != name]
        if not runs or not others:
            continue
        without = set.intersection(*others)
        if len(without) > len(common):
            logger.warning(
                f"{bench.eval_dir}: {name} removes {len(without) - len(common)} runs from the shared "
                f"denominator ({len(without)} -> {len(common)}); every model is scored on the smaller set"
            )
    return common


def write_shared_rawbases(key: str) -> str:
    """Persist a benchmark's shared run set beside its eval tables; return the path."""
    bench = BENCHMARKS[key]
    path = Path(bench.eval_dir) / "shared_rawbases.txt"
    write_text_atomic("\n".join(sorted(shared_rawbases(bench))) + "\n", path)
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
