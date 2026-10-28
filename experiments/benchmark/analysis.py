"""Run benchmark scoring and uncertainty once for every declared reference PSM."""

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from loguru import logger

from alphanovo.utils.figures.baselines import validate_model_names
from experiments.benchmark.bootstrap_metrics import bootstrap_group
from experiments.benchmark.curve_products import curve_settings, write_pr_catalog
from experiments.benchmark.evaluation import align_predictions, load_references
from experiments.benchmark.pr_reporting import (
    PrCurveCatalog,
    PrCurveRequirements,
    PrCurveSettings,
    load_regime_pr_curves,
    load_species_pr_curves,
)
from experiments.benchmark.ptm_holdout_bootstrap import write_bootstrap_cell
from experiments.benchmark.scoring import _safe_name, score_predictions, write_scores
from experiments.benchmark.staging import normalize_species


def _configured_path(value: str, parent: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (parent / path).resolve()


def load_scoring_inputs(config_path: Path) -> tuple[dict[str, Any], pd.DataFrame, Path, dict[str, Path]]:
    """Load configured references and model paths shared by scoring entry points.

    Parameters
    ----------
    config_path : pathlib.Path
        YAML with independent ``references``, ``models`` and ``output_root``.
        Relative paths resolve beside the configuration file.

    Returns
    -------
    tuple[dict, pandas.DataFrame, pathlib.Path, dict[str, pathlib.Path]]
        Configuration, validated full references, output root and prediction paths.
    """
    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text())
    validate_model_names(config["models"])
    reference_paths = [_configured_path(entry["path"], config_path.parent) for entry in config["references"]]
    root = _configured_path(config["output_root"], config_path.parent)
    model_paths = {name: _configured_path(path, config_path.parent) for name, path in config["models"].items()}
    if not model_paths:
        raise ValueError("models must contain at least one formatted prediction input")
    for source in [*reference_paths, *model_paths.values(), config_path]:
        if source.is_relative_to(root):
            raise ValueError("scored outputs must be outside configured source directories")
    references = load_references(config["references"], parent=config_path.parent)
    for name in [*model_paths, *references["dataset"].unique(), *references["species"].unique()]:
        _safe_name(name)
    assert len(references) > 0
    return config, references, root, model_paths


def _write_uncertainty(root: Path, frames: dict[str, pd.DataFrame], settings: dict[str, object]) -> None:
    options = {name: settings[name] for name in ("num_replicates", "seed", "chunk_size", "resampling_unit")}
    first = next(iter(frames.values()))
    for dataset in first["dataset"].unique():
        selected = {model: frame.loc[frame["dataset"].eq(dataset)] for model, frame in frames.items()}
        directory = root / "bootstrap" / "results" / _safe_name(dataset)
        for species in first.loc[first["dataset"].eq(dataset), "species"].unique():
            group = {model: frame.loc[frame["species"].eq(species)] for model, frame in selected.items()}
            bootstrap_group(group, directory / _safe_name(species) / "bootstrap", **options)
        bootstrap_group(selected, directory / "macro" / "bootstrap", macro=True, **options)


def _selected_groups(
    groups: dict[str, dict[str, list[str]]], references: pd.DataFrame, selected: pd.DataFrame
) -> dict[str, dict[str, list[str]]]:
    retained = {}
    for dataset, dataset_groups in groups.items():
        available = set(references.loc[references["dataset"].eq(dataset), "species"])
        wanted = set(selected.loc[selected["dataset"].eq(dataset), "species"])
        for name, species in dataset_groups.items():
            _safe_name(name)
            if not species or len(species) != len(set(species)) or not set(species) <= available:
                raise ValueError(f"pooled group {dataset}/{name} has an invalid reference cohort")
            if set(species) <= wanted:
                retained.setdefault(dataset, {})[name] = species
    return retained


def _write_pooled_groups(
    root: Path, frames: dict[str, pd.DataFrame], settings: dict[str, object], groups: dict[str, dict[str, list[str]]]
) -> None:
    options = {name: settings[name] for name in ("num_replicates", "seed", "chunk_size", "resampling_unit")}
    for dataset, dataset_groups in groups.items():
        for name, species in dataset_groups.items():
            selected = {
                model: frame.loc[frame["dataset"].eq(dataset) & frame["species"].isin(species)]
                for model, frame in frames.items()
            }
            prefix = root / "bootstrap" / "regimes" / _safe_name(dataset) / _safe_name(name) / "bootstrap"
            bootstrap_group(selected, prefix, group_name=name, **options)


def _write_curves(
    root: Path, frames: dict[str, pd.DataFrame], settings: PrCurveSettings, groups: dict[str, dict[str, list[str]]]
) -> None:
    reference = next(iter(frames.values()))
    counts = {
        dataset: group.groupby("species", sort=False).size().to_dict()
        for dataset, group in reference.groupby("dataset", sort=False)
    }
    species = {dataset: list(count) for dataset, count in counts.items()}
    names = {dataset: {normalize_species(name): name for name in labels} for dataset, labels in species.items()}
    if any(len(names[dataset]) != len(labels) for dataset, labels in species.items()):
        raise ValueError("reference species identities collide during curve normalization")
    requirements = PrCurveRequirements(
        expected_species=species, expected_models={dataset: list(frames) for dataset in species}
    )
    catalog = load_species_pr_curves(root, species, [], settings, requirements)
    curves = {
        dataset: {names[dataset][name]: models for name, models in cohorts.items()}
        for dataset, cohorts in catalog.curves.items()
    }
    availability = catalog.availability.copy()
    availability["species"] = [names[row.dataset][row.species] for row in availability.itertuples(index=False)]
    availability["n_total"] = [counts[row.dataset][row.species] for row in availability.itertuples(index=False)]
    for dataset, cohorts in curves.items():
        for name, models in cohorts.items():
            assert all(frame.attrs["n_total"] == counts[dataset][name] for frame in models.values())
    write_pr_catalog(root, PrCurveCatalog(curves, availability), settings)
    if not groups:
        return
    pooled, outcomes = {}, []
    for dataset, dataset_groups in groups.items():
        pooled[dataset] = load_regime_pr_curves(root, dataset, list(dataset_groups.items()), list(frames), settings)
        for name, members in dataset_groups.items():
            total = sum(counts[dataset][member] for member in members)
            for model, frame in frames.items():
                curve = pooled[dataset][name].get(model)
                if curve is not None:
                    assert curve.attrs["n_total"] == total
                    curve.attrs["species_members"] = members
                outcomes.append(
                    {
                        "dataset": dataset,
                        "species": name,
                        "model": model,
                        "n_total": total,
                        "status": "observed"
                        if curve is not None
                        else "insufficient_variation"
                        if "score" in frame
                        else "unsweepable",
                        "detail": "" if curve is not None else "no confidence curve for the complete reference cohort",
                    }
                )
    write_pr_catalog(root, PrCurveCatalog(pooled, pd.DataFrame(outcomes)), settings, kind="regimes")


def run_analysis(config_path: Path, cohort: tuple[str, str] | None = None) -> Path:
    """Calculate and save scores, uncertainty and curves for a declared population.

    Parameters
    ----------
    config_path : pathlib.Path
        YAML with independent references, model predictions, output root and
        explicit ``bootstrap`` and ``curves`` calculation settings.
    cohort : tuple[str, str], optional
        Exact dataset/species selection. Alignment validates all configured
        predictions before selecting this cohort; unavailable predictions remain
        reference misses. Pooled groups are calculated only when every declared
        member belongs to the selection.

    Returns
    -------
    pathlib.Path
        Completed analysis root, scoped under ``species/dataset/species`` when
        one cohort was selected. The destination must not already exist.
    """
    config, references, root, model_paths = load_scoring_inputs(config_path)
    selected = pd.Series(data=True, index=references.index)
    if cohort is not None:
        dataset, species = cohort
        selected = references["dataset"].eq(dataset) & references["species"].eq(species)
        if not selected.any():
            raise ValueError(f"reference cohort contains no PSMs for dataset={dataset!r}, species={species!r}")
        root = root / "species" / _safe_name(dataset) / _safe_name(species)
    settings = curve_settings(config["curves"])
    bootstrap = {
        name: config["bootstrap"][name] for name in ("num_replicates", "seed", "chunk_size", "resampling_unit")
    }
    groups = _selected_groups(config.get("pooled_groups", {}), references, references.loc[selected])
    frames = {
        model: score_predictions(align_predictions(path, references).loc[selected.to_numpy()], model)
        for model, path in model_paths.items()
    }
    assert all(len(frame) == int(selected.sum()) for frame in frames.values())
    root.mkdir(parents=True, exist_ok=False)
    logger.remove()
    logger.add(sys.stdout)
    log_sink = logger.add(root / "analysis.log")
    try:
        write_scores(root, frames)
        _write_uncertainty(root, frames, bootstrap)
        if "ptm_holdout" in references.loc[selected, "dataset"].unique():
            write_bootstrap_cell(
                root / "metrics" / "ptm_holdout_bootstrap.parquet",
                root / "psm",
                "ptm_holdout",
                int(bootstrap["num_replicates"]),
                int(bootstrap["seed"]),
                resampling_unit=str(bootstrap["resampling_unit"]),
            )
        _write_pooled_groups(root, frames, bootstrap, groups)
        _write_curves(root, frames, settings, groups)
        logger.info("Analyzed {} reference PSMs for each of {} models", int(selected.sum()), len(frames))
    finally:
        logger.remove(log_sink)
    return root
