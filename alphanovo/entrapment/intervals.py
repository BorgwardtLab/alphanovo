"""Within-search bootstrap intervals for the mean entrapment FDP over a set of panels.

The interval describes how precisely a fixed set of searches estimates its mean FDP, not how
the FDP would vary across other target species. Each replicate redraws the members of every
panel with replacement and keeps the scores the search reported, so it captures which panel
members happen to be discovered but not variability of the search engine. Shuffled panels
are redrawn by target/shuffle pair. Foreign panels redraw their target and entrapment members
separately, which keeps the entrapment ratio fixed. One draw per panel applies to every
accepted set, and panels are drawn independently.

A panel without entrapment discoveries contributes no variability, so intervals over panels
with few entrapment discoveries understate the uncertainty of their mean.
"""

from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd

from alphanovo.entrapment.estimators import PanelDiscoveries, weighted_estimates
from alphanovo.utils.bootstrap import BootstrapSettings, multinomial_weights, percentile_interval

ESTIMATORS = ("lower_bound", "combined", "paired")


def _is_permutation(rows: np.ndarray, n_members: int) -> bool:
    return np.array_equal(np.sort(rows), np.arange(n_members))


def resampled_estimates(
    discoveries: PanelDiscoveries, n_replicates: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Bootstrap the Wen et al. estimates of one panel.

    Parameters
    ----------
    discoveries : PanelDiscoveries
        Output of :func:`alphanovo.entrapment.estimators.panel_discoveries`.
    n_replicates : int
        Number of bootstrap replicates.
    rng : numpy.random.Generator
        Generator advanced in place.

    Returns
    -------
    dict of str to numpy.ndarray
        Estimates shaped ``(replicates, accepted sets)``.

    Raises
    ------
    ValueError
        If a paired panel has a member outside the pairs or in several pairs.
    """
    n_target, n_entrap = len(discoveries.target), len(discoveries.entrapment)
    if discoveries.pairs is None:
        target_rng, entrap_rng = rng.spawn(2)
        batches = zip(
            multinomial_weights(n_target, n_replicates, target_rng),
            multinomial_weights(n_entrap, n_replicates, entrap_rng),
            strict=True,
        )
    else:
        pair_target, pair_entrap = discoveries.pairs.T
        if not (_is_permutation(pair_target, n_target) and _is_permutation(pair_entrap, n_entrap)):
            raise ValueError("Resampling pairs requires every panel member in exactly one pair.")

        def pair_batches() -> Iterator[tuple[np.ndarray, np.ndarray]]:
            for pair_weights in multinomial_weights(len(pair_target), n_replicates, rng):
                target_weights = np.zeros((len(pair_weights), n_target), dtype=pair_weights.dtype)
                entrap_weights = np.zeros((len(pair_weights), n_entrap), dtype=pair_weights.dtype)
                target_weights[:, pair_target] = pair_weights
                entrap_weights[:, pair_entrap] = pair_weights
                yield target_weights, entrap_weights

        batches = pair_batches()
    estimators = [name for name in ESTIMATORS if name != "paired" or discoveries.pairs is not None]
    draws = {name: [] for name in estimators}
    for target_weights, entrap_weights in batches:
        estimates = weighted_estimates(discoveries, target_weights, entrap_weights)
        for name in estimators:
            draws[name].append(estimates[name])
    return {name: np.concatenate(chunks) for name, chunks in draws.items()}


def mean_fdp_intervals(
    panels: Sequence[PanelDiscoveries], conditions: pd.DataFrame, settings: BootstrapSettings
) -> pd.DataFrame:
    """Percentile intervals of the mean estimate over panels at every accepted set.

    Parameters
    ----------
    panels : sequence of PanelDiscoveries
        One entry per search, all over the same accepted sets and either all paired or
        all unpaired.
    conditions : pandas.DataFrame
        One row per accepted set, in column order, labelling the threshold and filter.
    settings : BootstrapSettings
        Replicate count, seed and confidence level.

    Returns
    -------
    pandas.DataFrame
        One row per accepted set and estimator with the ``conditions`` columns,
        ``estimator``, ``lower``, ``upper``, ``status`` and ``confidence_level``.
        Constant replicates give NaN limits with status ``"degenerate"``.
    """
    if len({panel.pairs is None for panel in panels}) != 1:
        raise ValueError("Average either paired or unpaired panels, not both.")
    if any(panel.target.shape[1] != len(conditions) for panel in panels):
        raise ValueError(f"Every panel needs one column per condition ({len(conditions)}).")
    rngs = np.random.default_rng(settings.seed).spawn(len(panels))
    totals: dict[str, np.ndarray] = {}
    for panel, rng in zip(panels, rngs, strict=True):
        for name, draws in resampled_estimates(panel, settings.replicates, rng).items():
            totals[name] = totals.get(name, 0) + draws
    n_units = sum(len(panel.target) + len(panel.entrapment) for panel in panels)
    frames = []
    for name, total in totals.items():
        limits = [
            percentile_interval(column, n_units, confidence_level=settings.confidence_level)
            for column in (total / len(panels)).T
        ]
        lower, upper, status = zip(*limits, strict=True)
        frames.append(
            conditions.reset_index(drop=True).assign(
                estimator=name, lower=lower, upper=upper, status=status, confidence_level=settings.confidence_level
            )
        )
    return pd.concat(frames, ignore_index=True)
