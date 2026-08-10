"""Percolator rescoring of Kaleidoscope PSMs, canonical and noncanonical estimated separately.

This is a **second, independent scoring route**, not a replacement for
:func:`kaleidoscope.fdr.ecdf_fdr`. Both are kept so the two can be compared on the same runs; the
comparison is the point of the module.

What the shipped route does and why it cannot work. A **PSM** is one peptide-spectrum match: one
row proposing that one mass spectrum was produced by one peptide. A **target** row proposes a
peptide the searched genome really encodes; a **decoy** row proposes a fabricated peptide it does
not, and decoys are the null sample every false-discovery-rate estimate is measured against. The
shipped pipeline ranks both by ``Score``, which is the de novo sequencing model's own confidence in
the peptide string. That number is produced before any genome search, so it says nothing about
whether the peptide was found in the genome, and targets and decoys never compete on it. Measured
over the 25 runs in ``.context/dark/runs``: on plasma the target median is 0.9949 and the decoy
median 0.9771, and no row anywhere reaches q <= 0.01. The hypothesis this module was built to test
is that a score measuring *how well the peptide explains the spectrum* is the missing ingredient.

**That hypothesis was tested here and it failed, for a reason specific to how this pipeline builds
decoys, and the reason is worth reading before reusing any of this.** pXg's decoy is a reversed
*peptide sequence* scored against the spectrum, so a spectral feature is comparing two different
peptides and separates them easily. This pipeline's decoy is a reversed *genome*: the peptide the
de novo model produced is identical in the target and the decoy row, and the two differ only in
where that peptide was found. For a PSM whose residues are fully ordered, a spectrum-reading
feature is therefore looking at literally the same peptide-spectrum pair in both classes and has
nothing to see. Measured on the out-of-fold score this module produces, MPNST noncanonical: pooled
target-vs-decoy AUC 0.567, 0.521 at fixed peptide length, and 0.474 on the fully ordered rows. The
features are not weak -- scoring a spectrum against its called peptide versus that peptide reversed
separates at AUC 0.95 -- they are being asked a question the decoy construction cannot answer. What
residual signal survives comes from **bags**, the positions where the de novo model committed to a
multiset of residues rather than an order, because there the forward and reversed references pick
different permutations.

The module is kept because that verdict is a measurement, and a measurement needs the instrument
that produced it to remain runnable and auditable.

The method is Percolator (Kall et al. 2007), as run by pXg (Choi & Paek, Mol Cell Proteomics 2024;
23(4):100743), via the ``mokapot`` implementation. Percolator is semi-supervised: it trains a
linear support vector machine to separate decoys from the targets that already look good, uses the
resulting score to re-select the good targets, and iterates. Cross-validation over folds split by
spectrum keeps a PSM from being scored by a model that saw it. The output per row is a **q-value**:
the smallest FDR at which that row would still be accepted. The learned per-feature weights are
reported alongside, because they are the answer to "which feature actually works".

**Canonical and noncanonical are estimated in separate mokapot runs, never one.** Canonical means
``Annotation == "CDS"``, a peptide from known protein-coding sequence -- the class the reference
genome already predicts and the class that is easy to identify. Noncanonical is every other
annotation, the "dark" proteome this pipeline exists to find. Pooling them lets the easy class set
the threshold for the hard one: pXg cites Woo et al. for a combined estimate that read 0.03% while
the true noncanonical FDR was 36%, and this project reproduced the same pathology from the other
direction, where pooling peptide lengths handed every non-CDS peptide the identical q of 0.957
while the easy class fixed the cutoff. Rows whose ``Annotation`` is null -- unmapped PSMs and
target-decoy collisions -- belong to neither class and are excluded before any fitting.

**Both q <= 0.01 and q <= 0.05 are reported.** pXg operates its noncanonical estimate at 5% and
reports 0.032 to 0.049 across ten samples; this project's decoy supply puts a hard floor near 0.03
on some strata. Reporting 1% alone would hide the result rather than measure it.

**The decoy supply, not the model, can decide the answer, and the ceiling says which.** Target-decoy
competition estimates the FDR above a threshold as ``(decoys + 1) / targets``, so no q-value in a
subset can exceed ``(n_decoys + 1) / n_targets``. This project's decoy supply is nowhere near the
1:1 that number assumes: pooled over the seven MPNST runs the canonical class has 229 decoys to
7,271 targets, and pooled over the eighteen plasma runs it has **16** decoys to 17,073 targets. At
229 decoys every q-value is already below 0.032, so a 5% cutoff accepts all 7,271 targets before
any feature is consulted. Every result therefore publishes ``q_ceiling`` and the cutoffs it makes
unconditional, and a subset thinner than :data:`kaleidoscope.fdr.CALIBRATION_DECOYS_MIN` decoys is
refused outright.

Feature contract, shared with the agents that build the table: one row per ``(sample, spec_idx)``,
identity columns ``sample``, ``spec_idx``, and carried columns ``Sequence``, ``Decoy``,
``Annotation``, ``competition_state``, plus one ``feat_``-prefixed float column per feature, signed
so that **larger is more target-like**. Errors must therefore already be negated by the producer
(``-abs(ppm)``, not ``abs(ppm)``); mokapot can learn a negative weight, but the reported weights are
only readable against a fixed convention. ``feat_score`` is added here from the run's own
``psm_results.parquet``: the incumbent ``Score`` is weak, not worthless, and Percolator is designed
to weight a weak feature appropriately rather than to have it withheld.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from loguru import logger
from mokapot import LinearPsmDataset, Model, PercolatorModel, brew
from mokapot.qvalues import tdc

from kaleidoscope.fdr import CALIBRATION_DECOYS_MIN, CALIBRATION_TARGETS_MIN
from kaleidoscope.result_io import publish_output_directory, validate_output_path, write_parquet

RESCORE_CONTRACT_KEY = "kaleidoscope.rescore_contract"

FEATURE_PREFIX = "feat_"
SCORE_FEATURE = "feat_score"

CANONICAL = "canonical"
NONCANONICAL = "noncanonical"
SUBSETS = (CANONICAL, NONCANONICAL)
CANONICAL_ANNOTATION = "CDS"

# Both operating points are published side by side. 0.01 is what the shipped pipeline reports;
# 0.05 is where pXg runs its noncanonical estimate and where this project's decoy supply allows
# any answer at all on the thin strata.
Q_CUTOFFS = (0.01, 0.05)

# Percolator's cross-validation folds. Folds are split by spectrum, so a PSM is never scored by a
# model trained on it. Three is mokapot's default and Percolator's.
MOKAPOT_FOLDS = 3
DEFAULT_TRAIN_FDR = 0.01
DEFAULT_SEED = 0

# Above this share of missing values a feature is dropped; below it, the incomplete rows are. The
# case that sets it is the Koina spectral angle, which is undefined for peptides outside Prosit's
# domain of 7 to 30 standard residues: 9.5% of plasma rows and 2.1% of MPNST rows, almost all of
# them unmapped, leaving 129 of 23,525 and 14 of 31,088 labelled rows to drop. Should Prosit ever
# be run on only part of a cohort, this threshold is what stops the column being imputed over.
MAX_MISSING_FRACTION = 0.2

IDENTITY_COLUMNS = ("sample", "spec_idx")
CARRIED_COLUMNS = ("Sequence", "Decoy", "Annotation", "competition_state")
RESCORE_COLUMNS = ("rescore_score", "rescore_q", "rescore_pep")

# The feature agents write one parquet per run under a shared root, split by producer: the
# spectral features are required, the Koina-predicted ones exist only for the runs that were sent
# to the prediction service. ``Score`` is read from the run's own result table, never from either.
SPECTRAL_FEATURE_DIR = "spectral"
KOINA_FEATURE_DIR = "koina"
PSM_RESULT_FILE = "psm_results.parquet"
RESCORED_PSM_FILE = "rescored_psms.parquet"
RESCORE_SUMMARY_FILE = "rescore_summary.csv"
RESCORE_WEIGHTS_FILE = "rescore_weights.csv"

# What mokapot names its output columns, and what this module renames them to. ``mokapot score`` is
# the SVM decision value: unbounded, higher is better, not a probability.
_MOKAPOT_COLUMNS = {
    "mokapot score": "rescore_score",
    "mokapot q-value": "rescore_q",
    "mokapot PEP": "rescore_pep",
}

# ``scored_by`` when mokapot kept its learned model rather than falling back to a single feature.
LEARNED_MODEL = "learned_model"

# mokapot raises rather than returns when a subset cannot support training at all. These are its
# trainability refusals, distinguished from a genuine bug by their message so a real error is never
# swallowed as a skipped subset. They all mean the same thing -- no target clears the threshold, so
# there is no positive class -- raised from each of the places that needs one: picking an initial
# direction, the training loop, calibrating scores across folds, and finally scikit-learn itself.
# On plasma this is the normal case rather than the exception; withhold peptide length and charge
# from the noncanonical class and nothing clears 5% at all, which is itself the ablation result.
_UNTRAINABLE_MESSAGES = (
    "No PSMs found below the 'eval_fdr'.",
    "No PSMs accepted at train_fdr",
    "No decoy PSMs were available for training.",
    "No target PSMs were available for training.",
    "No target PSMs were below the 'eval_fdr' threshold.",
    "Failed to calibrate scores between cross-validation folds",
    # Raised by scikit-learn, not mokapot, when the Percolator iteration has narrowed the positive
    # training set to nothing and the SVM is handed one class. Same condition, different library.
    "needs samples of at least 2 classes",
)


@dataclass(frozen=True)
class FitSpec:
    """How the Percolator model is fitted, and over what.

    Attributes
    ----------
    train_fdr
        FDR at which Percolator selects the targets it trains on, and at which mokapot compares its
        learned model against the best single feature.
    folds
        Cross-validation folds, split by spectrum.
    seed
        Seed for every random choice mokapot makes, so a rerun reproduces the result.
    model
        The mokapot model to fit. Defaults to :class:`mokapot.PercolatorModel`, a linear SVM whose
        regularization is chosen by grid search, which is what Percolator itself uses.
    shared_model
        Fit one model over both classes instead of one per class, then estimate each class's FDR
        against its own decoys. The FDR estimation is split either way; this only changes whether
        the two classes share a score scale. pXg splits at exactly this point, and a shared scale
        is what a downstream estimator needs in order to consume one ``rescore_score`` column.
        Off by default, because a shared fit lets the easy class choose the weights the hard class
        is then ranked by.
    """

    train_fdr: float = DEFAULT_TRAIN_FDR
    folds: int = MOKAPOT_FOLDS
    seed: int = DEFAULT_SEED
    model: Model | None = None
    shared_model: bool = False


DEFAULT_FIT = FitSpec()


@dataclass(frozen=True)
class LabelFloors:
    """How many rows of each label a class needs before it is fitted at all.

    Attributes
    ----------
    min_targets, min_decoys
        Defaulted to the same floors :mod:`kaleidoscope.fdr` applies, so the two scoring routes
        refuse the same strata.
    """

    min_targets: int = CALIBRATION_TARGETS_MIN
    min_decoys: int = CALIBRATION_DECOYS_MIN


DEFAULT_LABEL_FLOORS = LabelFloors()


@dataclass(frozen=True)
class FeaturePolicy:
    """Which ``feat_`` columns a fit may use.

    Attributes
    ----------
    max_missing
        Fraction of missing values above which a feature is dropped instead of its rows.
    exclude
        Feature names to withhold whatever their missingness, recorded in ``dropped_features`` as
        ``excluded_by_caller``. For ablations: dropping a known confound and re-reading the
        acceptance counts is how a feature set is shown to be more than the confound.
    """

    max_missing: float = MAX_MISSING_FRACTION
    exclude: Sequence[str] = ()


DEFAULT_FEATURE_POLICY = FeaturePolicy()


@dataclass(frozen=True)
class InputRoots:
    """The two directory trees a rescoring reads, written by different producers.

    Attributes
    ----------
    features
        Directory the feature agents write under: one parquet per run under
        :data:`SPECTRAL_FEATURE_DIR`, and under :data:`KOINA_FEATURE_DIR` for the runs that were
        sent to the prediction service.
    runs
        Directory holding the completed run directories, read only for their own ``Score``.
    """

    features: Path
    runs: Path

    def __post_init__(self) -> None:
        # Coerced rather than merely annotated: a str root survives construction and then fails on
        # the first ``/`` join, inside a read several frames below the caller that supplied it.
        object.__setattr__(self, "features", Path(self.features))
        object.__setattr__(self, "runs", Path(self.runs))


class _FeatureSelection(NamedTuple):
    """Which ``feat_`` columns a fit may use, and why the rest were rejected."""

    usable: tuple[str, ...]
    dropped: dict[str, str]


@dataclass(frozen=True)
class SubsetRescoring:
    """One mokapot run over one annotation class, fitted or refused.

    Attributes
    ----------
    subset
        ``"canonical"`` or ``"noncanonical"``.
    n_targets, n_decoys
        Rows of each label that went in, before any fitting. Reported even when the subset was
        refused, because the counts are the reason.
    reason
        ``"ok"`` when fitted, otherwise why not.
    features
        Feature columns offered to mokapot, in the order the weights are reported.
    weights
        Mean learned weight per feature across folds, on standardized features. Comparable between
        features within a subset; empty when no fold produced a trained linear model.
    fold_weights
        The per-fold weights the mean was taken over, so a reader can see fold-to-fold stability.
    scored_by
        ``"learned_model"``, or the name of the single feature mokapot fell back to when the
        learned model did not beat it. A fallback means Percolator found nothing to combine.
    accepted
        Target rows accepted at each cutoff in :data:`Q_CUTOFFS`.
    psms
        Identity, carried columns and :data:`RESCORE_COLUMNS` for every row scored. Empty when the
        subset was refused.
    """

    subset: str
    n_targets: int
    n_decoys: int
    reason: str
    features: tuple[str, ...]
    weights: dict[str, float]
    fold_weights: tuple[dict[str, float], ...]
    scored_by: str
    accepted: dict[float, int]
    psms: pd.DataFrame

    @property
    def ok(self) -> bool:
        """Whether mokapot actually fitted this subset."""
        return self.reason == "ok"

    @property
    def q_ceiling(self) -> float:
        """The largest q-value this subset's decoy sample can produce, for any row.

        mokapot estimates the FDR above a threshold as ``(decoys + 1) / targets`` and takes the
        q-value as the running minimum from the worst score upward, so no row can exceed the value
        at the very bottom of the ranking: ``(n_decoys + 1) / n_targets``. When that ceiling is
        below a cutoff, **every target clears the cutoff whatever the score does**, and the
        accepted count measures the decoy supply rather than the model. On the seven pooled MPNST
        runs the canonical class has 229 decoys against 7,271 targets, a ceiling of 0.032, so its
        7,271 acceptances at q <= 0.05 are exactly its target count and mean nothing.
        """
        return (self.n_decoys + 1) / self.n_targets if self.n_targets else float("nan")

    @property
    def unconditional_cutoffs(self) -> tuple[float, ...]:
        """Cutoffs at which :attr:`q_ceiling` accepts the whole target set regardless of score."""
        return tuple(cutoff for cutoff in Q_CUTOFFS if self.q_ceiling <= cutoff)


@dataclass(frozen=True)
class Rescoring:
    """The two subset runs and the pooled rows they scored.

    Attributes
    ----------
    subsets
        One :class:`SubsetRescoring` per entry of :data:`SUBSETS`, in that order.
    features
        Feature columns that survived :func:`select_features` and were offered to both subsets.
    dropped_features
        Feature columns that were not, mapped to why. A dropped feature is a finding about the
        feature table, not a silent loss.
    train_fdr
        The FDR at which Percolator selected its positive training examples.
    n_incomplete_rows
        Labelled rows dropped because they missed at least one kept feature. Zero unless a feature
        survived :func:`select_features` with some missing values.
    shared_model
        Whether one model was fitted over both classes rather than one per class. The FDR is
        estimated per class either way.
    psms
        Scored rows of every fitted subset, concatenated. A row carries the q-value of its own
        subset and of no other.
    """

    subsets: tuple[SubsetRescoring, ...]
    features: tuple[str, ...]
    dropped_features: dict[str, str]
    train_fdr: float
    n_incomplete_rows: int
    shared_model: bool
    psms: pd.DataFrame

    def subset(self, name: str) -> SubsetRescoring:
        """Return the run for one subset by name."""
        for result in self.subsets:
            if result.subset == name:
                return result
        raise KeyError(f"no such subset: {name}")


def annotation_subset(annotation: pd.Series) -> pd.Series:
    """Map each annotation to its FDR class.

    Parameters
    ----------
    annotation
        The ``Annotation`` column: ``"CDS"`` for known protein-coding sequence, another genomic
        category for a noncanonical peptide, or null for a row that mapped nowhere.

    Returns
    -------
    pandas.Series
        ``"canonical"``, ``"noncanonical"``, or null where the input was null.
    """
    subsets = pd.Series(NONCANONICAL, index=annotation.index, dtype="string")
    subsets[annotation.eq(CANONICAL_ANNOTATION)] = CANONICAL
    subsets[annotation.isna()] = pd.NA
    return subsets


def select_features(
    table: pd.DataFrame, *, feature_policy: FeaturePolicy = DEFAULT_FEATURE_POLICY
) -> _FeatureSelection:
    """Split the ``feat_`` columns into those a linear model can use and those it cannot.

    A support vector machine cannot be fitted through a missing value, and a column with no
    variance carries no information. Missingness is real here rather than hypothetical: the Koina
    spectral angle is undefined for peptides outside Prosit's domain of 7 to 30 standard residues,
    and it exists at all only for the runs that were sent to the prediction service. So the choice
    is between losing a feature and losing rows, and it is made by how much each costs. A feature
    missing on more than ``max_missing`` of rows is dropped, because imputing most of a column is
    inventing it; below that threshold the feature is kept and the incomplete rows are dropped
    instead, by :func:`rescore_table`, which counts them.

    Imputation is deliberately not offered. Filling a missing spectral angle with a low value makes
    "Prosit could not predict this peptide" indistinguishable from "the prediction did not match",
    which is the confound this project keeps finding.

    Parameters
    ----------
    table
        The rows that will actually be fitted, carrying ``feat_``-prefixed columns.
    feature_policy
        Which columns this fit may use at all; see :class:`FeaturePolicy`.

    Returns
    -------
    _FeatureSelection
        Usable feature names, sorted, and rejected feature name to reason. A name the caller
        excluded is rejected last, after the columns the table itself ruled out.

    Raises
    ------
    ValueError
        If a ``feat_`` column is not numeric. The contract says float; a string there is a bug in
        the producer, not a feature to be quietly dropped.
    """
    usable: list[str] = []
    dropped: dict[str, str] = {}
    for name in sorted(column for column in table.columns if column.startswith(FEATURE_PREFIX)):
        if not pd.api.types.is_numeric_dtype(table[name]):
            raise ValueError(f"feature column {name} is {table[name].dtype}, expected a numeric dtype")
        values = table[name].to_numpy(dtype=float, na_value=np.nan)
        observed = np.isfinite(values)
        missing = float(1.0 - observed.mean()) if len(values) else 1.0
        if missing > feature_policy.max_missing:
            dropped[name] = f"missing_in_{missing:.1%}_of_rows"
        elif not observed.any() or values[observed].min() == values[observed].max():
            dropped[name] = "constant"
        else:
            usable.append(name)
    for name in feature_policy.exclude:
        if name in usable:
            usable.remove(name)
            dropped[name] = "excluded_by_caller"
    return _FeatureSelection(tuple(usable), dropped)


def load_feature_table(run_names: Sequence[str], roots: InputRoots) -> pd.DataFrame:
    """Pool the feature tables of several completed runs and attach the incumbent score.

    For each run name, reads ``<roots.features>/spectral/<name>.parquet``, merges
    ``<roots.features>/koina/<name>.parquet`` when that run has one, and joins ``Score`` from
    ``<roots.runs>/<name>/psm_results.parquet`` as ``feat_score``.

    Parameters
    ----------
    run_names
        Run directory names, shared between the feature root and the run root.
    roots
        Where the two producers write; see :class:`InputRoots`.

    Returns
    -------
    pandas.DataFrame
        Every feature row of every run, concatenated. This still includes the unmapped rows the
        feature agents emit as a noise control; :func:`rescore_table` drops them.

    Raises
    ------
    ValueError
        If a required column is absent, a table repeats an identity, or the feature tables' exact
        identity and carried-field row sets differ from ``psm_results.parquet``.
    """
    if not run_names:
        raise ValueError("no runs given")
    table = pd.concat([_load_run_features(name, roots) for name in run_names], ignore_index=True)
    duplicated = int(table.duplicated(list(IDENTITY_COLUMNS)).sum())
    if duplicated:
        raise ValueError(f"feature table holds {duplicated} duplicate (sample, spec_idx) rows")
    return table


def rescore_table(
    table: pd.DataFrame,
    *,
    fit: FitSpec = DEFAULT_FIT,
    floors: LabelFloors = DEFAULT_LABEL_FLOORS,
    feature_policy: FeaturePolicy = DEFAULT_FEATURE_POLICY,
) -> Rescoring:
    """Rescore a feature table, fitting the canonical and noncanonical classes separately.

    Rows whose ``Annotation`` is null, and rows whose ``Decoy`` is neither ``"T"`` nor ``"D"``, are
    dropped first: an unmapped PSM has no annotation class and a target-decoy collision has no
    label, so neither can take part in a target-decoy competition. Features are then selected
    against what is left, so a feature is judged on the rows it would be fitted on rather than on
    the unmapped noise-control rows the feature table also carries.

    Parameters
    ----------
    table
        Feature table obeying the module contract.
    fit
        How the model is fitted, and whether one is fitted over both classes; see
        :class:`FitSpec`.
    floors
        How thin a class may be before it is refused rather than fitted; see :class:`LabelFloors`.
    feature_policy
        Which ``feat_`` columns the fit may use; see :class:`FeaturePolicy`.

    Returns
    -------
    Rescoring
        One result per subset, plus the pooled scored rows.
    """
    labelled = table.loc[table["Annotation"].notna() & table["Decoy"].isin(["T", "D"])].copy()
    features, dropped = select_features(labelled, feature_policy=feature_policy)
    for name, why in dropped.items():
        logger.warning("rescore: feature {} is unusable ({})", name, why)
    if not features:
        raise ValueError(f"no usable {FEATURE_PREFIX} columns in the feature table")

    complete = np.isfinite(labelled.loc[:, list(features)].to_numpy(dtype=float)).all(axis=1)
    n_incomplete = int((~complete).sum())
    if n_incomplete:
        logger.warning(
            "rescore: dropping {} of {} labelled rows that miss at least one kept feature",
            n_incomplete,
            len(labelled),
        )
    fitted = labelled.loc[complete].copy()
    fitted["subset"] = annotation_subset(fitted["Annotation"])
    logger.info(
        "rescore: {} rows, {} features, {} dropped, train_fdr={}",
        len(fitted),
        len(features),
        len(dropped),
        fit.train_fdr,
    )

    if fit.shared_model:
        results = _rescore_shared(fitted, features=features, fit=fit, floors=floors)
    else:
        results = tuple(
            _rescore_subset(fitted.loc[fitted["subset"].eq(name)], name, features=features, fit=fit, floors=floors)
            for name in SUBSETS
        )
    scored = [result.psms for result in results if not result.psms.empty]
    psms = pd.concat(scored, ignore_index=True) if scored else _empty_psms()
    return Rescoring(results, features, dropped, fit.train_fdr, n_incomplete, fit.shared_model, psms)


def summarize(rescoring: Rescoring) -> pd.DataFrame:
    """Return one row per subset: what went in, whether it was fitted, and what it accepted.

    ``q_ceiling`` and ``unconditional_at`` are published beside the acceptance counts so a count
    that the decoy supply forced cannot be read as a count the model earned. See
    :attr:`SubsetRescoring.q_ceiling`.
    """
    rows = []
    for result in rescoring.subsets:
        row: dict[str, object] = {
            "subset": result.subset,
            "n_targets": result.n_targets,
            "n_decoys": result.n_decoys,
            "fitted": result.ok,
            "reason": result.reason,
            "scored_by": result.scored_by,
            "train_fdr": rescoring.train_fdr,
            "n_incomplete_rows_dropped": rescoring.n_incomplete_rows,
            "shared_model": rescoring.shared_model,
            "q_ceiling": result.q_ceiling,
            "unconditional_at": ";".join(f"{cutoff:g}" for cutoff in result.unconditional_cutoffs),
        }
        for cutoff in Q_CUTOFFS:
            row[f"accepted_q_{cutoff:g}"] = result.accepted[cutoff]
        rows.append(row)
    return pd.DataFrame(rows)


def feature_weight_table(rescoring: Rescoring) -> pd.DataFrame:
    """Return the learned weight of every feature in every fitted subset, largest first.

    The weights are on standardized features, so within one subset they are directly comparable:
    a weight twice as large means a one-standard-deviation move in that feature shifts the score
    twice as far. They are not comparable to a weight from a different subset, which was fitted on
    a different sample with its own standardization.
    """
    rows = [
        {"subset": result.subset, "feature": feature, "weight": weight, "abs_weight": abs(weight)}
        for result in rescoring.subsets
        for feature, weight in sorted(result.weights.items(), key=lambda item: -abs(item[1]))
    ]
    return pd.DataFrame(rows, columns=["subset", "feature", "weight", "abs_weight"])


def run_rescoring(
    run_names: Sequence[str],
    out_dir: Path,
    *,
    roots: InputRoots,
    fit: FitSpec = DEFAULT_FIT,
    feature_policy: FeaturePolicy = DEFAULT_FEATURE_POLICY,
) -> Path:
    """Rescore completed runs and publish a new immutable result directory.

    Writes ``rescored_psms.parquet`` (one row per scored ``(sample, spec_idx)``, carrying
    :data:`RESCORE_COLUMNS` and the subset it was scored in), ``rescore_summary.csv`` and
    ``rescore_weights.csv``.

    Parameters
    ----------
    run_names
        Run directory names to pool.
    out_dir
        New directory to publish.
    roots
        Passed to :func:`load_feature_table`.
    fit, feature_policy
        Passed to :func:`rescore_table`.

    Returns
    -------
    pathlib.Path
        The published directory.
    """
    validate_output_path(out_dir)
    table = load_feature_table(run_names, roots)
    rescoring = rescore_table(table, fit=fit, feature_policy=feature_policy)
    with publish_output_directory(out_dir) as staged:
        write_parquet(
            rescoring.psms,
            staged / RESCORED_PSM_FILE,
            metadata_key=RESCORE_CONTRACT_KEY,
            contract=rescoring_contract(rescoring, run_names, fit=fit),
        )
        summarize(rescoring).to_csv(staged / RESCORE_SUMMARY_FILE, index=False)
        feature_weight_table(rescoring).to_csv(staged / RESCORE_WEIGHTS_FILE, index=False)
    return out_dir


def rescoring_contract(rescoring: Rescoring, run_names: Sequence[str], *, fit: FitSpec) -> dict[str, object]:
    """Return the JSON-serializable record of how one rescoring was produced."""
    return {
        "runs": list(run_names),
        "features": list(rescoring.features),
        "dropped_features": dict(rescoring.dropped_features),
        "n_incomplete_rows_dropped": rescoring.n_incomplete_rows,
        "shared_model": rescoring.shared_model,
        "train_fdr": rescoring.train_fdr,
        "folds": fit.folds,
        "seed": fit.seed,
        "q_cutoffs": [f"{cutoff:g}" for cutoff in Q_CUTOFFS],
        "subsets": [
            {
                "subset": result.subset,
                "n_targets": result.n_targets,
                "n_decoys": result.n_decoys,
                "reason": result.reason,
                "scored_by": result.scored_by,
                "weights": result.weights,
                "accepted": {f"{cutoff:g}": count for cutoff, count in result.accepted.items()},
                "q_ceiling": result.q_ceiling,
                "unconditional_at": [f"{cutoff:g}" for cutoff in result.unconditional_cutoffs],
            }
            for result in rescoring.subsets
        ],
    }


def _require_columns(table: pd.DataFrame, path: Path, columns: Sequence[str]) -> None:
    """Require ``columns`` in a table read from ``path``."""
    missing = set(columns) - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing {sorted(missing)}")


def _validate_unique_identities(table: pd.DataFrame, path: Path) -> None:
    """Reject repeated spectrum identities in a table read from ``path``."""
    duplicated = table.duplicated(list(IDENTITY_COLUMNS), keep=False)
    if duplicated.any():
        raise ValueError(f"{path} has {int(duplicated.sum())} rows with duplicate (sample, spec_idx) identities")


def _validate_row_set(
    authority: pd.DataFrame,
    candidate: pd.DataFrame,
    authority_path: Path,
    candidate_path: Path,
) -> None:
    """Require candidate identities and carried fields to equal the authoritative PSM rows."""
    _validate_unique_identities(authority, authority_path)
    _validate_unique_identities(candidate, candidate_path)
    authority_ids = pd.MultiIndex.from_frame(authority.loc[:, list(IDENTITY_COLUMNS)])
    candidate_ids = pd.MultiIndex.from_frame(candidate.loc[:, list(IDENTITY_COLUMNS)])
    missing = authority_ids.difference(candidate_ids)
    extra = candidate_ids.difference(authority_ids)
    if len(missing) or len(extra):
        raise ValueError(
            f"{candidate_path} identities differ from {authority_path}: {len(missing)} missing and {len(extra)} extra"
        )

    joined = authority.loc[:, [*IDENTITY_COLUMNS, *CARRIED_COLUMNS]].merge(
        candidate.loc[:, [*IDENTITY_COLUMNS, *CARRIED_COLUMNS]],
        on=list(IDENTITY_COLUMNS),
        how="inner",
        suffixes=("_authority", "_candidate"),
        validate="one_to_one",
    )
    drift: dict[str, int] = {}
    for column in CARRIED_COLUMNS:
        authority_values = joined[f"{column}_authority"]
        candidate_values = joined[f"{column}_candidate"]
        equal = authority_values.eq(candidate_values).fillna(value=False)
        equal |= authority_values.isna() & candidate_values.isna()
        if not equal.all():
            drift[column] = int((~equal).sum())
    if drift:
        raise ValueError(f"{candidate_path} carried fields differ from {authority_path}: {drift}")


def _load_run_features(run_name: str, roots: InputRoots) -> pd.DataFrame:
    """Read and validate one run's features, then attach its authoritative score."""
    merge_columns = (*IDENTITY_COLUMNS, *CARRIED_COLUMNS)
    spectral_path = roots.features / SPECTRAL_FEATURE_DIR / f"{run_name}.parquet"
    features = pd.read_parquet(spectral_path)
    _require_columns(features, spectral_path, merge_columns)
    if SCORE_FEATURE in features.columns or "Score" in features.columns:
        raise ValueError(f"{spectral_path} carries its own score; psm_results.parquet is the only authority")

    psm_path = roots.runs / run_name / PSM_RESULT_FILE
    psms = pd.read_parquet(psm_path)
    _require_columns(psms, psm_path, (*merge_columns, "Score"))
    _validate_row_set(psms, features, psm_path, spectral_path)

    koina_path = roots.features / KOINA_FEATURE_DIR / f"{run_name}.parquet"
    if koina_path.is_file():
        koina = pd.read_parquet(koina_path)
        _require_columns(koina, koina_path, merge_columns)
        _validate_row_set(psms, koina, psm_path, koina_path)
        payload = [*IDENTITY_COLUMNS, *(name for name in koina.columns if name.startswith(FEATURE_PREFIX))]
        features = features.merge(koina[payload], on=list(IDENTITY_COLUMNS), how="left", validate="one_to_one")

    score_payload = psms.loc[:, [*IDENTITY_COLUMNS, "Score"]]
    merged = features.merge(score_payload, on=list(IDENTITY_COLUMNS), how="left", validate="one_to_one")
    return merged.rename(columns={"Score": SCORE_FEATURE})


class _Fit(NamedTuple):
    """One completed mokapot fit: the rows it scored and what it learned."""

    scored: pd.DataFrame
    weights: dict[str, float]
    fold_weights: tuple[dict[str, float], ...]
    scored_by: str


def _fit_mokapot(rows: pd.DataFrame, *, features: tuple[str, ...], fit: FitSpec) -> _Fit | str:
    """Fit one Percolator model over ``rows``, or return why mokapot refused to train."""
    data = rows.loc[:, [*IDENTITY_COLUMNS, *CARRIED_COLUMNS, "subset", *features]].reset_index(drop=True)
    data["is_target"] = rows["Decoy"].eq("T").to_numpy()
    dataset = LinearPsmDataset(
        data,
        target_column="is_target",
        spectrum_columns=list(IDENTITY_COLUMNS),
        peptide_column="Sequence",
        feature_columns=list(features),
        copy_data=False,
        rng=fit.seed,
    )
    try:
        confidence, models = brew(
            dataset,
            PercolatorModel(train_fdr=fit.train_fdr, rng=fit.seed) if fit.model is None else fit.model,
            test_fdr=fit.train_fdr,
            folds=fit.folds,
            rng=fit.seed,
        )
    except (RuntimeError, ValueError) as error:
        if not any(message in str(error) for message in _UNTRAINABLE_MESSAGES):
            raise
        return f"mokapot_could_not_train: {error}"

    scored = _scored_rows(confidence, data)
    fold_weights = _fold_weights(models)
    return _Fit(scored, _mean_weights(fold_weights, features), fold_weights, _scored_by(scored, data, features))


def _rescore_subset(
    rows: pd.DataFrame,
    subset: str,
    *,
    features: tuple[str, ...],
    fit: FitSpec,
    floors: LabelFloors,
) -> SubsetRescoring:
    """Run mokapot over one annotation class, or refuse it and say why."""
    counts = _label_counts(rows)
    refusal = _guard(counts, subset, floors=floors) or _trainable(counts, subset, train_fdr=fit.train_fdr)
    if refusal:
        return _refused(subset, counts, refusal, features)

    fitted = _fit_mokapot(rows, features=features, fit=fit)
    if isinstance(fitted, str):
        logger.warning("rescore: skipping {} subset ({})", subset, fitted)
        return _refused(subset, counts, fitted, features)
    return _report(subset, counts, fitted, fitted.scored, features)


def _rescore_shared(
    rows: pd.DataFrame,
    *,
    features: tuple[str, ...],
    fit: FitSpec,
    floors: LabelFloors,
) -> tuple[SubsetRescoring, ...]:
    """Fit one model over both classes, then estimate each class's FDR on its own rows.

    This is what pXg literally does: it rescores every PSM with one Percolator model and only then
    splits the FDR estimation. It buys one score on one scale, which is what a downstream estimator
    such as :func:`kaleidoscope.fdr.ecdf_fdr` needs; it costs the guarantee that the noncanonical
    weights were not set by the canonical rows, which is why the separate fits remain the default.
    """
    pooled = _label_counts(rows)
    refusal = _trainable(pooled, "pooled", train_fdr=fit.train_fdr)
    fitted = refusal or _fit_mokapot(rows, features=features, fit=fit)
    results = []
    for subset in SUBSETS:
        counts = _label_counts(rows.loc[rows["subset"].eq(subset)])
        if isinstance(fitted, str):
            results.append(_refused(subset, counts, fitted, features))
            continue
        # A class too thin to calibrate still keeps the score the shared model gave it, with no
        # q-value. A downstream estimator needs one score column over every row; publishing the
        # score without a q-value says "ranked, not calibrated" instead of dropping the rows.
        scored = fitted.scored.loc[fitted.scored["subset"].eq(subset)].copy()
        thin = _guard(counts, subset, floors=floors)
        if thin:
            scored["rescore_q"] = np.nan
            results.append(_refused(subset, counts, thin, features, scored))
            continue
        # Re-run target-decoy competition inside the class. The shared model gives one ranking;
        # the FDR of the noncanonical class must still be measured against noncanonical decoys
        # alone, or the canonical rows set its threshold, which is the Woo et al. failure.
        scored["rescore_q"] = tdc(scored["rescore_score"].to_numpy(dtype=float), scored["Decoy"].eq("T").to_numpy())
        results.append(_report(subset, counts, fitted, scored, features))
    return tuple(results)


class _LabelCounts(NamedTuple):
    n_targets: int
    n_decoys: int


def _label_counts(rows: pd.DataFrame) -> _LabelCounts:
    is_target = rows["Decoy"].eq("T").to_numpy()
    return _LabelCounts(int(is_target.sum()), int((~is_target).sum()))


def _guard(counts: _LabelCounts, subset: str, *, floors: LabelFloors) -> str:
    """Return why this class is too thin to estimate an FDR on, or an empty string."""
    if counts.n_targets >= floors.min_targets and counts.n_decoys >= floors.min_decoys:
        return ""
    reason = (
        f"fewer_than_{floors.min_targets}_targets"
        if counts.n_targets < floors.min_targets
        else f"fewer_than_{floors.min_decoys}_decoys"
    )
    logger.warning(
        "rescore: skipping {} subset ({}); it has {} targets and {} decoys, "
        "and needs at least {} and {} to fit a model",
        subset,
        reason,
        counts.n_targets,
        counts.n_decoys,
        floors.min_targets,
        floors.min_decoys,
    )
    return reason


def _trainable(counts: _LabelCounts, label: str, *, train_fdr: float) -> str:
    """Refuse a training set whose every target clears ``train_fdr`` by arithmetic alone.

    Percolator's loop needs the threshold to *select*: it trains on the targets that already look
    good against all the decoys, then re-selects. When ``(n_decoys + 1) / n_targets <= train_fdr``
    no target can ever fail the threshold, so every target is a positive example at every iteration
    and there is nothing to select. mokapot then breaks silently rather than loudly: its
    cross-validation calibration rescales each fold by ``(score - min accepted target) / (min
    accepted target - median decoy)``, and with every target accepted the minimum sits below the
    decoy median, so the denominator is negative and the whole fold's score is **negated**. Measured
    on pooled MPNST canonical, 261 decoys to 9,342 targets, ceiling 0.028: at ``train_fdr=0.01`` the
    fit is sound, target-vs-decoy AUC 0.914 over 249 distinct q-values; at ``train_fdr=0.05`` the
    same rows give AUC 0.086 and one single q-value for every row.
    """
    ceiling = (counts.n_decoys + 1) / counts.n_targets if counts.n_targets else float("nan")
    if ceiling > train_fdr:
        return ""
    logger.warning(
        "rescore: skipping {} ({} decoys against {} targets cap every q-value at {:.4f}, at or below "
        "train_fdr={}); every target would be a training positive and mokapot inverts the score",
        label,
        counts.n_decoys,
        counts.n_targets,
        ceiling,
        train_fdr,
    )
    return f"q_ceiling_{ceiling:.4g}_at_or_below_train_fdr_{train_fdr:g}"


def _refused(
    subset: str,
    counts: _LabelCounts,
    reason: str,
    features: tuple[str, ...],
    scored: pd.DataFrame | None = None,
) -> SubsetRescoring:
    rows = _empty_psms() if scored is None else scored
    return SubsetRescoring(subset, *counts, reason, features, {}, (), "", dict.fromkeys(Q_CUTOFFS, 0), rows)


def _report(
    subset: str,
    counts: _LabelCounts,
    fitted: _Fit,
    scored: pd.DataFrame,
    features: tuple[str, ...],
) -> SubsetRescoring:
    """Count acceptances, warn about the two ways a count can mislead, and package the result."""
    accepted = {cutoff: int((scored["Decoy"].eq("T") & scored["rescore_q"].le(cutoff)).sum()) for cutoff in Q_CUTOFFS}
    if fitted.scored_by != LEARNED_MODEL:
        logger.warning("rescore: {} subset ranked by the single feature {}", subset, fitted.scored_by)
    logger.info(
        "rescore: {} subset fitted on {} targets and {} decoys, accepted {} at q<=0.01 and {} at q<=0.05",
        subset,
        counts.n_targets,
        counts.n_decoys,
        accepted[0.01],
        accepted[0.05],
    )
    result = SubsetRescoring(
        subset, *counts, "ok", features, fitted.weights, fitted.fold_weights, fitted.scored_by, accepted, scored
    )
    if result.unconditional_cutoffs:
        logger.warning(
            "rescore: {} subset has {} decoys against {} targets, so no q-value can exceed {:.4f}; "
            "its acceptance at q<={} is its whole target set whatever the score does",
            subset,
            counts.n_decoys,
            counts.n_targets,
            result.q_ceiling,
            ";".join(f"{cutoff:g}" for cutoff in result.unconditional_cutoffs),
        )
    return result


def _scored_rows(confidence: object, data: pd.DataFrame) -> pd.DataFrame:
    """Join mokapot's target and decoy confidence estimates back onto the rows that produced them.

    mokapot splits its output in two, targets in ``confidence_estimates`` and decoys in
    ``decoy_confidence_estimates``, and keeps only the best match per spectrum. One row per
    ``(sample, spec_idx)`` goes in, so every row must come back; a shortfall would silently
    understate every count and is raised instead.
    """
    estimates = pd.concat(
        [confidence.confidence_estimates["psms"], confidence.decoy_confidence_estimates["psms"]],
        ignore_index=True,
    )
    estimates = estimates.loc[:, [*IDENTITY_COLUMNS, *_MOKAPOT_COLUMNS]].rename(columns=_MOKAPOT_COLUMNS)
    carried = data.loc[:, [*IDENTITY_COLUMNS, *CARRIED_COLUMNS, "subset"]]
    scored = carried.merge(estimates, on=list(IDENTITY_COLUMNS), how="inner", validate="one_to_one")
    if len(scored) != len(data):
        raise RuntimeError(f"mokapot returned {len(scored)} of {len(data)} rows")
    return scored


def _fold_weights(models: Sequence[Model]) -> tuple[dict[str, float], ...]:
    """Return the standardized linear weights of every fold whose model was actually trained."""
    weights = []
    for fold_model in models:
        coefficients = getattr(fold_model.estimator, "coef_", None)
        if coefficients is None:
            continue
        weights.append(dict(zip(fold_model.features, coefficients.ravel().tolist(), strict=True)))
    return tuple(weights)


def _mean_weights(fold_weights: Sequence[Mapping[str, float]], features: tuple[str, ...]) -> dict[str, float]:
    """Average the per-fold weights, or return nothing if no fold trained."""
    if not fold_weights:
        return {}
    return {name: float(np.mean([weights[name] for weights in fold_weights])) for name in features}


def _scored_by(scored: pd.DataFrame, data: pd.DataFrame, features: tuple[str, ...]) -> str:
    """Name the single feature mokapot fell back to, or report that it kept its learned model.

    When the learned model accepts fewer PSMs than the best single feature does, mokapot discards
    the model and copies that feature's raw values into the score, negated if smaller was better.
    The published weights then describe a model that is not what ranked the rows, so the fallback
    has to be visible. It is detected by value rather than by parsing a log line.
    """
    with_features = scored.merge(
        data.loc[:, [*IDENTITY_COLUMNS, *features]], on=list(IDENTITY_COLUMNS), validate="one_to_one"
    )
    score = with_features["rescore_score"].to_numpy(dtype=float)
    for name in features:
        values = with_features[name].to_numpy(dtype=float)
        if np.array_equal(score, values) or np.array_equal(score, -values):
            return name
    return LEARNED_MODEL


def _empty_psms() -> pd.DataFrame:
    """Return the empty scored-row frame a refused subset contributes."""
    columns = [*IDENTITY_COLUMNS, *CARRIED_COLUMNS, "subset", *RESCORE_COLUMNS]
    return pd.DataFrame({name: pd.Series(dtype="float64" if name in RESCORE_COLUMNS else "object") for name in columns})
