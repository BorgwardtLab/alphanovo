"""Combine PSM features into one calibration score.

The ECDF mixture estimator consumes a single score. This learns that score from the available
features against the competition's own target and decoy labels, in the same arrangement pXg
uses: a discriminative model produces a score, and target-decoy competition then consumes it.
The estimator is unchanged.

Three properties are load-bearing:

1. Only unambiguous labels train the model. ``competition._competition_state`` emits five
   states, two of which are deliberate no-calls; training on those would teach the model to
   score ambiguity as evidence.
2. Scores are cross-fitted. A spectrum's score comes from a fold that did not see it, so a
   model cannot memorise the population it is later asked to rank.
3. The model fails closed. Below a named training population it returns the raw score and says
   so, matching the calibration's own posture of rejecting rather than guessing.

The model is a regularised logistic regression rather than an imported gradient booster: with
a handful of linear features the extra dependency buys nothing, and a closed-form gradient
keeps the numerics inspectable.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from kaleidoscope.separation import LABELLED_STATES

# The one-dimensional ECDF tolerates a hundred targets. A multi-feature model fitted on that
# many rows would track noise, so the floor here is deliberately higher.
MIN_RESCORE_TARGETS = 500
MIN_RESCORE_DECOYS = 500

RESCORE_FOLDS = 3
RESCORE_L2 = 1.0
RESCORE_MAX_ITERATIONS = 200


@dataclass(frozen=True)
class RescoreOutcome:
    """What the rescorer did, and on what evidence."""

    applied: bool
    reason: str
    features: tuple[str, ...] = ()
    n_targets: int = 0
    n_decoys: int = 0
    weights: dict[str, float] = field(default_factory=dict)


def usable_features(psms: pd.DataFrame, candidates: tuple[str, ...]) -> tuple[str, ...]:
    """Return candidate features that are present and finite for every labelled row.

    A feature carrying a missing value for any labelled spectrum is excluded rather than
    imputed: imputation would invent evidence, and on real cohorts an absent feature means the
    upstream data never produced it. ``score_delta`` is absent whenever the de novo beam was
    written out top-1 only.

    Parameters
    ----------
    psms : pandas.DataFrame
        Competed PSM results.
    candidates : tuple[str, ...]
        Feature column names to consider.

    Returns
    -------
    tuple[str, ...]
        The usable subset, in the given order.
    """
    assert candidates, "at least one candidate feature must be offered"
    labelled = psms.loc[psms["competition_state"].isin(LABELLED_STATES)]
    usable = []
    for name in candidates:
        if name not in psms.columns:
            continue
        values = pd.to_numeric(labelled[name], errors="coerce").to_numpy(dtype=float)
        if len(values) and np.isfinite(values).all():
            usable.append(name)
    assert len(usable) <= len(candidates), "selection cannot invent a feature"
    return tuple(usable)


def _standardise(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre and scale columns, leaving constant columns untouched."""
    assert matrix.ndim == 2, "a design matrix is two-dimensional"
    centre = matrix.mean(axis=0)
    spread = matrix.std(axis=0)
    spread = np.where(spread > 0, spread, 1.0)
    assert (spread > 0).all(), "a scale factor must be positive"
    return (matrix - centre) / spread, centre, spread


def _fit_logistic(design: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Fit L2-regularised logistic weights, intercept last."""
    assert design.ndim == 2, "a design matrix is two-dimensional"
    assert len(design) == len(labels), "every row needs a label"
    augmented = np.hstack([design, np.ones((len(design), 1))])

    def objective(weights: np.ndarray) -> tuple[float, np.ndarray]:
        logits = augmented @ weights
        # log(1 + exp(z)) evaluated stably for large |z|.
        loss = float(np.mean(np.logaddexp(0.0, logits) - labels * logits))
        penalty = RESCORE_L2 * float(weights[:-1] @ weights[:-1]) / (2 * len(design))
        probability = 1.0 / (1.0 + np.exp(-logits))
        gradient = augmented.T @ (probability - labels) / len(design)
        gradient[:-1] += RESCORE_L2 * weights[:-1] / len(design)
        return loss + penalty, gradient

    start = np.zeros(augmented.shape[1])
    result = minimize(objective, start, jac=True, method="L-BFGS-B", options={"maxiter": RESCORE_MAX_ITERATIONS})
    assert len(result.x) == augmented.shape[1], "the fit must return one weight per column"
    return result.x


def _fold_assignments(count: int, folds: int, seed: int) -> np.ndarray:
    """Assign rows to folds deterministically."""
    assert count > 0, "an empty population cannot be folded"
    assert folds >= 2, "cross-fitting needs at least two folds"
    return np.random.default_rng(seed).integers(0, folds, size=count)


def combined_score(
    psms: pd.DataFrame,
    candidates: tuple[str, ...],
    *,
    seed: int = 20260805,
) -> tuple[np.ndarray, RescoreOutcome]:
    """Return a cross-fitted combined score for every row, and what was done.

    Parameters
    ----------
    psms : pandas.DataFrame
        Competed PSM results carrying ``competition_state``, ``Score``, and the candidates.
    candidates : tuple[str, ...]
        Feature columns to combine.
    seed : int, optional
        Fold-assignment seed, fixed so a run reproduces.

    Returns
    -------
    tuple[numpy.ndarray, RescoreOutcome]
        Score per row, and the outcome record. When the rescorer declines, the raw ``Score``
        is returned unchanged and the outcome says why.
    """
    assert "Score" in psms.columns, "the raw score is the fallback and must be present"
    assert "competition_state" in psms.columns, "rescoring needs the competition labels"
    raw = psms["Score"].to_numpy(dtype=float)
    features = usable_features(psms, candidates)
    if len(features) < 2:
        return raw, RescoreOutcome(applied=False, reason="fewer_than_two_usable_features", features=features)
    labelled_mask = psms["competition_state"].isin(LABELLED_STATES).to_numpy()
    is_target = psms["competition_state"].eq("target").to_numpy()
    n_targets = int((labelled_mask & is_target).sum())
    n_decoys = int((labelled_mask & ~is_target).sum())
    if n_targets < MIN_RESCORE_TARGETS or n_decoys < MIN_RESCORE_DECOYS:
        return raw, RescoreOutcome(
            applied=False,
            reason="insufficient_labelled_population",
            features=features,
            n_targets=n_targets,
            n_decoys=n_decoys,
        )
    matrix = psms[list(features)].to_numpy(dtype=float)
    design, centre, spread = _standardise(matrix[labelled_mask])
    labels = is_target[labelled_mask].astype(float)
    folds = _fold_assignments(len(design), RESCORE_FOLDS, seed)
    scores = np.array(raw, dtype=float)
    labelled_positions = np.flatnonzero(labelled_mask)
    for fold in range(RESCORE_FOLDS):
        held_out = folds == fold
        if held_out.all() or not held_out.any():
            continue
        weights = _fit_logistic(design[~held_out], labels[~held_out])
        scores[labelled_positions[held_out]] = design[held_out] @ weights[:-1] + weights[-1]
    unlabelled = ~labelled_mask
    if unlabelled.any():
        # Unlabelled rows never enter calibration, but a mixed score column would be
        # meaningless; project them through a model fitted on the whole labelled set.
        full = _fit_logistic(design, labels)
        projected = (matrix[unlabelled] - centre) / spread
        scores[unlabelled] = projected @ full[:-1] + full[-1]
    weights_all = _fit_logistic(design, labels)
    return scores, RescoreOutcome(
        applied=True,
        reason="ok",
        features=features,
        n_targets=n_targets,
        n_decoys=n_decoys,
        weights=dict(zip(features, (float(value) for value in weights_all[:-1]), strict=True)),
    )
