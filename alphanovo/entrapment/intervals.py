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

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alphanovo.entrapment.estimators import PanelDiscoveries, weighted_estimates
from alphanovo.utils.bootstrap import BootstrapSettings, multinomial_weights, percentile_interval

REPLICATES = 20_000


def _resampled_estimates(
    discoveries: PanelDiscoveries, n_replicates: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Bootstrap the Wen et al. estimates of one panel, shaped ``(replicates, accepted sets)``."""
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
        covered = np.array_equal(np.sort(pair_target), np.arange(n_target)) and np.array_equal(
            np.sort(pair_entrap), np.arange(n_entrap)
        )
        if not covered:
            raise ValueError("Resampling pairs requires every panel member in exactly one pair.")
        # Each member takes the multiplicity of its pair.
        target_order, entrap_order = np.argsort(pair_target), np.argsort(pair_entrap)
        batches = (
            (weights[:, target_order], weights[:, entrap_order])
            for weights in multinomial_weights(len(pair_target), n_replicates, rng)
        )
    estimators = ["lower_bound", "combined"] + ([] if discoveries.pairs is None else ["paired"])
    draws = {name: [] for name in estimators}
    for target_weights, entrap_weights in batches:
        estimates = weighted_estimates(discoveries, target_weights, entrap_weights)
        for name in estimators:
            draws[name].append(estimates[name])
    return {name: np.concatenate(chunks) for name, chunks in draws.items()}


def mean_fdp_intervals(
    panels: Sequence[tuple[str, PanelDiscoveries]], conditions: pd.DataFrame, confidence_level: float
) -> pd.DataFrame:
    """Percentile intervals of the mean estimate over the panels of each arm at every accepted set.

    Parameters
    ----------
    panels : sequence of (str, PanelDiscoveries)
        Arm and discoveries of each search. All panels share the accepted sets, and the
        panels of one arm are either all paired or all unpaired.
    conditions : pandas.DataFrame
        One row per accepted set, in column order, labelling the threshold and filter.
    confidence_level : float
        Coverage of the central percentile interval.

    Returns
    -------
    pandas.DataFrame
        One row per arm, accepted set and estimator with the ``conditions`` columns,
        ``arm``, ``estimator``, ``lower``, ``upper`` and ``confidence_level``.
    """
    settings = BootstrapSettings(replicates=REPLICATES, confidence_level=confidence_level)
    if any(discoveries.target.shape[1] != len(conditions) for _, discoveries in panels):
        raise ValueError(f"Every panel needs one column per condition ({len(conditions)}).")
    rngs = np.random.default_rng(settings.seed).spawn(len(panels))
    frames = []
    for arm in sorted({arm for arm, _ in panels}):
        members = [
            (discoveries, rng) for (panel_arm, discoveries), rng in zip(panels, rngs, strict=True) if panel_arm == arm
        ]
        if len({discoveries.pairs is None for discoveries, _ in members}) != 1:
            raise ValueError(f"The {arm} panels mix paired and unpaired panels.")
        totals: dict[str, np.ndarray] = {}
        for discoveries, rng in members:
            for name, draws in _resampled_estimates(discoveries, settings.replicates, rng).items():
                totals[name] = totals.get(name, 0) + draws
        n_units = sum(len(discoveries.target) + len(discoveries.entrapment) for discoveries, _ in members)
        for name, total in totals.items():
            limits = [
                percentile_interval(column, n_units, confidence_level=confidence_level)[:2]
                for column in (total / len(members)).T
            ]
            lower, upper = zip(*limits, strict=True)
            frames.append(
                conditions.reset_index(drop=True).assign(
                    arm=arm, estimator=name, lower=lower, upper=upper, confidence_level=confidence_level
                )
            )
    return pd.concat(frames, ignore_index=True)
