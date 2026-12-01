"""Save and load precision-curve estimates without repeating their calculation."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from loguru import logger

from experiments.benchmark.pr_reporting import PrBootstrapConfig, PrCurveCatalog, PrCurveSettings
from experiments.benchmark.scoring import safe_name

CurveKind = Literal["species", "regimes"]
_IDENTITIES = ["dataset", "species", "model"]
_STATUSES = {"observed", "unsweepable", "insufficient_variation"}


def curve_settings(values: Mapping[str, Any]) -> PrCurveSettings:
    """Read explicitly configured curve resolution and uncertainty.

    Parameters
    ----------
    values : mapping
        ``n_points`` and ``bootstrap``. A bootstrap mapping declares
        ``num_replicates``, ``confidence_level`` and ``seed``; null omits bands.

    Returns
    -------
    PrCurveSettings
        Validated calculation settings.
    """
    bootstrap = values["bootstrap"]
    return PrCurveSettings(
        n_points=values["n_points"],
        bootstrap=None
        if bootstrap is None
        else PrBootstrapConfig(**{key: bootstrap[key] for key in ("num_replicates", "confidence_level", "seed")}),
    )


def _directory(root: Path, kind: CurveKind) -> Path:
    if kind not in {"species", "regimes"}:
        raise ValueError(f"unknown curve product kind: {kind!r}")
    return root / ("curves" if kind == "species" else "regime_curves")


def _prefix(directory: Path, dataset: str, species: str, model: str) -> Path:
    return directory / safe_name(dataset) / safe_name(model) / safe_name(species)


def _validate_availability(frame: pd.DataFrame) -> None:
    if not {*_IDENTITIES, "status", "detail", "n_total"} <= set(frame):
        raise ValueError("curve availability is missing required columns")
    if frame.empty or frame.duplicated(_IDENTITIES).any() or not frame["status"].isin(_STATUSES).all():
        raise ValueError("curve availability must contain unique, complete analysis outcomes")
    counts = frame["n_total"].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts <= 0).any() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError("curve availability requires positive reference PSM counts")


def load_psm_counts(root: Path, dataset: str) -> dict[str, int]:
    """Read the complete saved reference population for one benchmark.

    Parameters
    ----------
    root : pathlib.Path
        Analysis directory containing species curve availability.
    dataset : str
        Exact benchmark identity in the saved analysis.

    Returns
    -------
    dict[str, int]
        PSM counts for every reference species, including cohorts without
        sweepable model confidence scores.
    """
    availability = pd.read_csv(
        root / "curves" / "availability.csv", dtype=dict.fromkeys(_IDENTITIES, str), keep_default_na=False
    )
    _validate_availability(availability)
    selected = availability.loc[availability["dataset"].eq(dataset)]
    if selected.empty:
        raise ValueError(f"saved curve availability has no reference population for {dataset!r}")
    counts = {}
    for species, group in selected.groupby("species", sort=False):
        if not group["n_total"].eq(group["n_total"].iloc[0]).all():
            raise ValueError(f"{dataset}/{species}: model reference PSM counts disagree")
        counts[str(species)] = int(group["n_total"].iloc[0])
    return counts


def _validate_curve(frame: pd.DataFrame, count: int, settings: PrCurveSettings) -> None:
    if (
        frame.empty
        or len(frame) > settings.n_points
        or not {"recall", "coverage", "precision", "threshold"} <= set(frame)
    ):
        raise ValueError("saved precision curve has an invalid threshold table")
    if not {"n_total", "n_predictions", "n_scored"} <= set(frame.attrs):
        raise ValueError("saved curve is missing reference population metadata")
    if frame.attrs["n_total"] != count or frame.attrs["n_predictions"] != count:
        raise ValueError("saved curve population disagrees with reference PSMs")
    if not 0 < frame.attrs["n_scored"] <= count:
        raise ValueError("saved curve scored population exceeds reference PSMs")
    values = frame[["recall", "coverage", "precision"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any() or frame["threshold"].isna().any():
        raise ValueError("saved curve contains invalid rates or confidence thresholds")
    band_columns = {
        f"{metric}_precision_ci_{suffix}" for metric in ("recall", "coverage") for suffix in ("low", "high", "support")
    }
    if settings.bootstrap is None:
        if band_columns.intersection(frame) or any(key.startswith("bootstrap_") for key in frame.attrs):
            raise ValueError("saved confidence bands disagree with curve settings")
        return
    if (
        not band_columns <= set(frame)
        or frame.attrs.get("bootstrap_replicates") != settings.bootstrap.num_replicates
        or frame.attrs.get("bootstrap_confidence_level") != settings.bootstrap.confidence_level
        or frame.attrs.get("bootstrap_seed") != settings.bootstrap.seed
    ):
        raise ValueError("saved confidence bands disagree with curve settings")


def write_pr_catalog(
    root: Path,
    catalog: PrCurveCatalog,
    settings: PrCurveSettings,
    *,
    regime_groups: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
) -> None:
    """Persist calculated curves, their metadata and every availability outcome.

    Parameters
    ----------
    root : pathlib.Path
        Analysis output directory.
    catalog : PrCurveCatalog
        Calculated curves and explicit outcomes for every configured combination.
    settings : PrCurveSettings
        Settings used for the calculation, stored once for rendering.
    regime_groups : mapping, optional
        Member species to record for each regime in ``regime_curves``.
        Omit for individual species products in ``curves``.
    """
    _validate_availability(catalog.availability)
    observed = {
        (row.dataset, row.species, row.model)
        for row in catalog.availability.itertuples(index=False)
        if row.status == "observed"
    }
    actual = {
        (dataset, species, model)
        for dataset, groups in catalog.curves.items()
        for species, models in groups.items()
        for model in models
    }
    if actual != observed:
        raise ValueError("saved curves disagree with their availability outcomes")
    counts = catalog.availability.set_index(_IDENTITIES)["n_total"]
    directory = _directory(root, "species" if regime_groups is None else "regimes")
    directory.mkdir(parents=True, exist_ok=True)
    for dataset, species, model in sorted(actual):
        frame = catalog.curves[dataset][species][model]
        _validate_curve(frame, counts.loc[(dataset, species, model)], settings)
        prefix = _prefix(directory, dataset, species, model)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(prefix.parent / f"{prefix.name}.csv", index=False, float_format="%.17g")
        attributes = frame.attrs.copy()
        if regime_groups is not None:
            attributes["species_members"] = list(regime_groups[dataset][species])
        (prefix.parent / f"{prefix.name}.attrs.json").write_text(
            json.dumps(attributes, indent=2, allow_nan=False) + "\n"
        )
    availability = catalog.availability
    if regime_groups is not None:
        for (dataset, model), outcomes in availability.groupby(["dataset", "model"], sort=False):
            if outcomes["status"].eq("unsweepable").all():
                logger.warning(f"{model}/{dataset}: correctness-only export has no confidence to rank; omitting")
            for label in outcomes.loc[outcomes["status"].eq("insufficient_variation"), "species"]:
                logger.warning(f"{model}/{label}: insufficient score variation for a precision-recall curve")
        # Regime products list every model together under its configured group.
        availability = pd.concat([group for _, group in availability.groupby(["dataset", "species"], sort=False)])
        availability = availability[[*_IDENTITIES, "n_total", "status", "detail"]]
    availability.to_csv(directory / "availability.csv", index=False)
    (directory / "settings.json").write_text(json.dumps(asdict(settings), indent=2, allow_nan=False) + "\n")


def load_pr_catalog(
    root: Path,
    expected_species: Mapping[str, Sequence[str]],
    expected_models: Mapping[str, Sequence[str]],
    expected_counts: Mapping[str, Mapping[str, int]],
    *,
    kind: CurveKind = "species",
) -> PrCurveCatalog:
    """Read declared saved curve products with their original scientific settings.

    Parameters
    ----------
    root : pathlib.Path
        Analysis directory containing saved products.
    expected_species, expected_models : mapping
        Exact requested cohort and model identities for each dataset. Explicit
        selections may use a subset of the completed analysis.
    expected_counts : mapping
        Independent PSM counts for every requested cohort.
    kind : {"species", "regimes"}
        Select species curves or pooled groups; group labels occupy species keys.

    Returns
    -------
    PrCurveCatalog
        Saved estimates and explicit unavailable outcomes, without recalculation.
    """
    if (
        not expected_species
        or set(expected_species) != set(expected_models)
        or set(expected_species) != set(expected_counts)
    ):
        raise ValueError("curve requirements must identify the same datasets")
    requested = set()
    for dataset, species in expected_species.items():
        models = expected_models[dataset]
        counts = expected_counts[dataset]
        if not species or not models or len(species) != len(set(species)) or len(models) != len(set(models)):
            raise ValueError("curve requirements must contain unique nonempty cohorts and models")
        if set(species) != set(counts) or any(count <= 0 for count in counts.values()):
            raise ValueError("curve requirements must provide each reference PSM count")
        requested.update((dataset, name, model) for name in species for model in models)
    directory = _directory(root, kind)
    settings = curve_settings(json.loads((directory / "settings.json").read_text()))
    availability = pd.read_csv(
        directory / "availability.csv", dtype=dict.fromkeys(_IDENTITIES, str), keep_default_na=False
    )
    _validate_availability(availability)
    selected = availability.loc[
        [identity in requested for identity in availability[_IDENTITIES].itertuples(index=False, name=None)]
    ].copy()
    if set(selected[_IDENTITIES].itertuples(index=False, name=None)) != requested:
        raise ValueError("saved curve availability does not cover the requested cohort")
    curves = {dataset: {species: {} for species in names} for dataset, names in expected_species.items()}
    for row in selected.itertuples(index=False):
        if row.n_total != expected_counts[row.dataset][row.species]:
            raise ValueError("saved curve population disagrees with reference PSMs")
        if row.status != "observed":
            continue
        prefix = _prefix(directory, row.dataset, row.species, row.model)
        frame = pd.read_csv(prefix.parent / f"{prefix.name}.csv", float_precision="round_trip")
        frame.attrs.update(json.loads((prefix.parent / f"{prefix.name}.attrs.json").read_text()))
        _validate_curve(frame, expected_counts[row.dataset][row.species], settings)
        curves[row.dataset][row.species][row.model] = frame
    return PrCurveCatalog(curves, selected.reset_index(drop=True))


def pooled_regime_key(regime: str) -> str:
    """Return the product directory key for a pooled digest regime.

    Parameters
    ----------
    regime : str
        Digest regime name used in the figure data.

    Returns
    -------
    str
        Name used in the pooled curve and bootstrap products.
    """
    return regime.lower().replace("-", "_").replace(" ", "_")


def load_saved_regime_curves(
    root: Path,
    dataset: str,
    groups: Sequence[tuple[str, Sequence[str]]],
    models: list[str],
    counts: dict[str, int],
) -> dict[str, dict[str, pd.DataFrame]]:
    """Read saved curves for the declared digest groups without recalculation.

    Parameters
    ----------
    root : pathlib.Path
        Standard analysis output directory.
    dataset : str
        Dataset identity shared by the saved products and reference counts.
    groups : sequence of (str, sequence of str)
        Display labels and their member species. Pooled configuration keys use
        lowercase labels with spaces and hyphens replaced by underscores.
    models : list[str]
        Required model identities.
    counts : dict[str, int]
        Full reference PSM counts by species.

    Returns
    -------
    dict[str, dict[str, pandas.DataFrame]]
        Saved curves keyed by display label and model.
    """
    labels = [label for label, _ in groups]
    if not groups or len(labels) != len(set(labels)) or any(not label or not species for label, species in groups):
        raise ValueError("Digest groups require unique labels and nonempty species membership")
    members = [species for _, species_group in groups for species in species_group]
    if len(members) != len(set(members)) or set(members) != set(counts):
        raise ValueError("Digest groups must partition the reference species exactly once")
    curves = {}
    for label, species_group in groups:
        pooled = len(species_group) > 1
        key = pooled_regime_key(label) if pooled else species_group[0]
        catalog = load_pr_catalog(
            root,
            {dataset: [key]},
            {dataset: models},
            {dataset: {key: sum(counts[species] for species in species_group)}},
            kind="regimes" if pooled else "species",
        )
        unavailable = catalog.availability.loc[~catalog.availability["status"].eq("observed")]
        if not unavailable.empty:
            raise ValueError(f"Required saved precision curves are unavailable: {unavailable.to_dict('records')}")
        selected = catalog.curves[dataset][key]
        if pooled and any(set(frame.attrs["species_members"]) != set(species_group) for frame in selected.values()):
            raise ValueError(f"Saved curve members disagree with digest group {label!r}")
        curves[label] = selected
    return curves
