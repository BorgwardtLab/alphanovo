"""Score-based selection with paired reference-backbone uncertainty."""

import json
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.bootstrap import paired_cluster_sums
from alphanovo.utils.metrics import MassRecallAtFDR
from experiments.benchmark.bootstrap_metrics import cluster_layout, interval
from experiments.benchmark.evaluation import ENTRY_KEYS


def _native_scores(frame: pd.DataFrame) -> np.ndarray:
    return pd.to_numeric(frame["score"], errors="raise").to_numpy(dtype=float)


def attach_peptide_identities(frames: Mapping[str, pd.DataFrame], identities: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Attach canonical predicted peptide identities to aligned benchmark entries.

    Parameters
    ----------
    frames : mapping of str to pandas.DataFrame
        Scored PSMs keyed by model. Entries use the prepared identity columns
        ``dataset``, ``species``, ``input_file`` and ``input_entry_id``.
    identities : pandas.DataFrame
        Exactly one identity per model and scored entry, with ``model``, the
        corresponding entry keys and ``predicted_peptide_id``. Identifiers must
        preserve modifications and already equate I/L. Empty identities may
        occur for predictions retained by none of the requested score cutoffs.

    Returns
    -------
    dict of str to pandas.DataFrame
        New scored frames in the supplied model order, retaining every original
        column, entry order and index, with only ``predicted_peptide_id`` added.

    Raises
    ------
    ValueError
        If identities have a different model roster, missing, duplicate or extra
        entries, incomplete keys, or would overwrite an existing identity column.
    """
    if not frames:
        raise ValueError("Require at least one scored model")
    identity_keys = ["model", *ENTRY_KEYS]
    required = {*identity_keys, "predicted_peptide_id"}
    if not required <= set(identities):
        raise ValueError(f"Peptide identities must contain {sorted(required)}")
    if set(identities["model"]) != set(frames):
        raise ValueError("Peptide identity models must exactly match the scored model roster")
    if identities[identity_keys].isna().any().any() or identities.duplicated(identity_keys).any():
        raise ValueError("Peptide identities require known, unique model and entry keys")
    attached = {}
    for model, frame in frames.items():
        if "predicted_peptide_id" in frame:
            raise ValueError(f"{model}: predicted_peptide_id already exists")
        if (
            not set(ENTRY_KEYS) <= set(frame)
            or frame[ENTRY_KEYS].isna().any().any()
            or frame.duplicated(ENTRY_KEYS).any()
        ):
            raise ValueError(f"{model}: scored entries require known, unique keys {ENTRY_KEYS}")
        selected = identities.loc[identities["model"].eq(model)].set_index(ENTRY_KEYS)["predicted_peptide_id"]
        entries = pd.MultiIndex.from_frame(frame[ENTRY_KEYS])
        if len(selected) != len(frame) or not entries.isin(selected.index).all():
            raise ValueError(f"{model}: peptide identities must match every scored entry without extras")
        attached[model] = frame.assign(predicted_peptide_id=selected.reindex(entries).to_numpy())
        assert attached[model].index.equals(frame.index)
    return attached


def count_unique_peptides(frame: pd.DataFrame, thresholds: Sequence[float] | np.ndarray) -> np.ndarray:
    """Count unique modified predicted peptides at inclusive native score cutoffs.

    Parameters
    ----------
    frame : pandas.DataFrame
        Scored predictions with ``score``, binary ``emitted`` and a nonempty
        ``predicted_peptide_id`` for every prediction retained by at least one
        requested cutoff. Unselected predictions may have unavailable identities.
        These canonical identities must already equate I/L while preserving
        modifications and their positions. Reference ``backbone_id`` values
        are not used. Pool species before calling; an identity repeated across
        species or spectra is counted once.
    thresholds : sequence of float or numpy.ndarray
        One-dimensional native score cutoffs. Retain predictions whose finite
        scores are greater than or equal to each cutoff. NaN means no qualifying
        selection and returns zero; infinite cutoffs are invalid. An empty
        vector or only NaN cutoffs does not require available peptide identities.

    Returns
    -------
    numpy.ndarray
        Integer unique-peptide counts in the supplied threshold order. The
        maximum eligible score per identity determines its inclusion, so no
        cutoff fitting or per-threshold deduplication is performed.
    """
    cutoffs = np.asarray(thresholds, dtype=float)
    if cutoffs.ndim != 1 or np.isinf(cutoffs).any():
        raise ValueError("Require a one-dimensional vector of finite or NaN score thresholds")
    required = {"score", "emitted", "predicted_peptide_id"}
    if not required <= set(frame):
        raise ValueError(f"Predicted peptide counts require {sorted(required)}")
    if not frame["emitted"].isin([True, False]).all():
        raise ValueError("Prediction emission flags must be binary")
    scores = _native_scores(frame)
    counts = np.zeros(cutoffs.shape, dtype=np.int64)
    finite = np.isfinite(cutoffs)
    if not finite.any():
        return counts
    eligible = frame["emitted"].to_numpy(dtype=bool) & np.isfinite(scores) & (scores >= cutoffs[finite].min())
    identities = frame.loc[eligible, "predicted_peptide_id"]
    if not identities.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("Every retained prediction requires a nonempty predicted_peptide_id string")
    scores_max = pd.Series(scores[eligible], index=identities.to_numpy()).groupby(level=0, sort=False).max().to_numpy()
    scores_max.sort()
    counts[finite] = len(scores_max) - np.searchsorted(scores_max, cutoffs[finite], side="left")
    assert ((counts >= 0) & (counts <= len(scores_max))).all()
    assert not counts[~finite].any()
    return counts


def validate_frames(frames: Mapping[str, pd.DataFrame]) -> None:
    """Check that every model scored the same reference PSMs.

    Parameters
    ----------
    frames : mapping of str to pandas.DataFrame
        Scored PSMs for each model, with entry identities, backbones, scores and correctness.

    Raises
    ------
    ValueError
        If a model is missing columns or its reference population differs from the first model's.
    """
    if not frames:
        raise ValueError("Require at least one scored model")
    reference = next(iter(frames.values()))
    reference_columns = [*ENTRY_KEYS, "backbone_id"]
    required = {*reference_columns, "score", "emitted", "is_correct"}
    for model, frame in frames.items():
        if frame.empty or not required <= set(frame):
            raise ValueError(f"{model}: scored PSMs must contain {sorted(required)}")
        if frame[reference_columns].isna().any().any() or frame.duplicated(ENTRY_KEYS).any():
            raise ValueError(f"{model}: reference entries must have unique identities and known backbones")
        if (
            not frame[reference_columns]
            .reset_index(drop=True)
            .equals(reference[reference_columns].reset_index(drop=True))
        ):
            raise ValueError(f"{model}: models must share reference entries and order")
        if not frame[["emitted", "is_correct"]].isin([True, False]).all().all():
            raise ValueError(f"{model}: emission and correctness must be binary")
        emitted = frame["emitted"].to_numpy(dtype=bool)
        correct = frame["is_correct"].to_numpy(dtype=bool)
        if (correct & ~emitted).any():
            raise ValueError(f"{model}: empty predictions cannot be correct")


def _summarize_selections(
    frames: Mapping[str, pd.DataFrame], selections: Mapping[str, np.ndarray], *, num_replicates: int, seed: int
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    if num_replicates < 2:
        raise ValueError("Require at least two bootstrap replicates")
    assert frames.keys() == selections.keys()
    reference = next(iter(frames.values()))
    selected_counts = []
    for model, frame in frames.items():
        retained = selections[model]
        selected_counts.extend((retained, retained & frame["is_correct"].to_numpy(dtype=bool)))
    membership, _, units = cluster_layout(reference["backbone_id"].to_numpy(dtype=str), "backbone")
    # Retained and correct counts occupy adjacent columns for each model.
    selected = np.column_stack(selected_counts).astype(np.float64)
    counts = selected.sum(axis=0).reshape(-1, 2).astype(np.int64)
    assert ((counts[:, 1] >= 0) & (counts[:, 1] <= counts[:, 0]) & (counts[:, 0] <= len(reference))).all()
    sampled = paired_cluster_sums(
        {"selected": (membership, selected)}, units, num_replicates, np.random.default_rng(seed)
    )
    answered, matched = sampled["selected"].reshape(num_replicates, len(frames), 2).transpose(2, 0, 1)
    draws = np.full((num_replicates, len(frames)), np.nan)
    np.divide(matched, answered, out=draws, where=answered > 0)
    assert not np.isinf(draws).any()
    records = []
    for index, (model, (retained, correct)) in enumerate(zip(frames, counts, strict=True)):
        precision = float(correct / retained) if retained else float("nan")
        low, high, status = interval(draws[:, index], precision, units)
        records.append(
            {
                "model": model,
                "reference_entries": len(reference),
                "reference_backbones": units,
                "retained_predictions": int(retained),
                "correct_retained_predictions": int(correct),
                "precision": precision,
                "ci_low": low,
                "ci_high": high,
                "interval_status": status,
                "num_replicates": num_replicates,
                "seed": seed,
                "resampling_unit": "backbone",
                "replicates_finite": int(np.isfinite(draws[:, index]).sum()),
            }
        )
    return pd.DataFrame(records), {model: draws[:, index] for index, model in enumerate(frames)}


def _precision_prefix(frame: pd.DataFrame, metric: MassRecallAtFDR) -> tuple[list[dict], np.ndarray, str]:
    scores = _native_scores(frame)
    eligible = frame["emitted"].to_numpy(dtype=bool) & np.isfinite(scores)
    if not eligible.any():
        return [], eligible, "no_scored_predictions"
    matches = frame["is_correct"].to_numpy(dtype=bool)
    _, cutoff = metric.find_recall_at_fdr(matches[eligible], scores[eligible])
    if cutoff == float("inf"):
        return [], np.zeros(len(frame), dtype=bool), "no_qualifying_cutoff"
    assert np.isfinite(cutoff)
    retained = eligible & (scores >= cutoff)
    count = int(retained.sum())
    assert 0 < count <= eligible.sum()
    correct = int(matches[retained].sum())
    precision = correct / count
    assert precision >= 1 - metric.fdr
    score_max = float(scores[eligible].max())
    intervals = [
        {
            "score_low": cutoff,
            "score_high": score_max,
            "rank_start": 1,
            "rank_stop": count,
            "retained_predictions": count,
            "correct_retained_predictions": correct,
            "precision_cumulative_start": float(matches[eligible & (scores == score_max)].mean()),
            "precision_cumulative_end": precision,
        }
    ]
    assert not (retained & ~eligible).any()
    return intervals, retained, "selected"


def summarize_pseudo_fdr(
    frames: Mapping[str, pd.DataFrame], fdr_target: float = 0.05, *, num_replicates: int = 5000, seed: int = 42
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Summarize selections from the canonical mass-recall-at-FDR cutoff.

    Parameters
    ----------
    frames : mapping of str to pandas.DataFrame
        Pooled scored PSMs aligned across models by ``dataset``, ``species``,
        ``input_file`` and ``input_entry_id``. Each entry supplies its reference
        ``backbone_id``, ``score``, ``emitted`` and ``is_correct``.
    fdr_target : float, default=0.05
        Maximum cumulative incorrect fraction, between zero (inclusive) and one.
        Sort finite scores of nonempty predictions from highest to lowest and
        evaluate every complete tied-score group. Select the last endpoint whose
        cumulative precision is at least ``1 - fdr_target`` and retain every
        prediction through that endpoint, including earlier below-target dips.
        No interpolation or origin anchor enters selection.
    num_replicates, seed : int
        Paired backbone bootstrap settings. Selected cutoffs are held fixed.

    Returns
    -------
    pandas.DataFrame
        Retained entry counts, recomputed subset precision, empirical error
        fractions, native cutoffs and one JSON-encoded score interval per nonempty
        prefix. Bounds are inclusive and ranks are one-based among eligible
        predictions. Cumulative precision at the interval's start/end refers to
        the endpoints of its first/last whole score group; the start can be below
        target. Empty selections have no score intervals, count zero and
        undefined precision/error fraction. Confidence intervals condition on
        the selected cutoffs; same-cohort selection uncertainty is not
        included and this does not establish out-of-sample FDR control.
    dict of str to numpy.ndarray
        Paired fixed-selection precision replicates, one array per model.
    """
    if not np.isfinite(fdr_target) or not 0 <= fdr_target < 1:
        raise ValueError("Require a finite pseudo-FDR target in [0, 1)")
    validate_frames(frames)
    precision_target = 1 - fdr_target
    metric = MassRecallAtFDR(Alphabet(), fdr=fdr_target)
    selected = {model: _precision_prefix(frame, metric) for model, frame in frames.items()}
    selections = {model: values[1] for model, values in selected.items()}
    summary, draws = _summarize_selections(frames, selections, num_replicates=num_replicates, seed=seed)
    retained, correct = summary["retained_predictions"], summary["correct_retained_predictions"]
    assert summary.loc[retained.gt(0), "precision"].ge(precision_target).all()
    return summary.assign(
        selection_rule="pseudo_fdr",
        selection_geometry="score_prefix",
        fdr_target=fdr_target,
        precision_target=precision_target,
        native_score_threshold=[
            values[0][0]["score_low"] if values[0] else float("nan") for values in selected.values()
        ],
        score_intervals=[json.dumps(values[0], allow_nan=False) for values in selected.values()],
        interval_count=[len(values[0]) for values in selected.values()],
        score_comparison=">=",
        selection_status=[values[2] for values in selected.values()],
        empirical_fdr=(retained - correct) / retained.where(retained.gt(0)),
        threshold_fitting="same_benchmark",
        interval_conditioning="selected_threshold_fixed",
    ), draws
