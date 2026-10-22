"""Score configured, formatted model predictions with AlphaNovo's shared metrics."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import typer
import yaml
from loguru import logger

from alphanovo.utils.figures.baselines import validate_model_names
from alphanovo.utils.metrics import mass_aa_match_count, mass_peptide_match
from experiments.benchmark.bootstrap_metrics import COUNT_COLUMNS, _reduce, bootstrap_group
from experiments.benchmark.scoring_inputs import align_predictions, load_references

HEADLINE_METRICS = {
    "pep_recall": "test/mass_precision_recall_batched_pep_recall",
    "pep_precision": "test/mass_precision_recall_batched_pep_precision",
    "aa_recall": "test/mass_precision_recall_batched_aa_recall",
    "aa_precision": "test/mass_precision_recall_batched_aa_prec",
}


def score_predictions(aligned: pd.DataFrame, model: str) -> pd.DataFrame:
    """Calculate spectrum-level counts from normalized residue masses.

    Parameters
    ----------
    aligned : pandas.DataFrame
        Predictions aligned to the independent reference population by
        :func:`experiments.benchmark.scoring_inputs.align_predictions`.
    model : str
        Canonical model name recorded in the scored output.

    Returns
    -------
    pandas.DataFrame
        Spectrum identities, correctness, emission, amino-acid counts and
        available native confidence. Matching uses AlphaNovo's existing metrics.
    """
    if not model or aligned.empty:
        raise ValueError("scoring requires a model name and reference spectra")
    frame = aligned.drop(columns=["pred_masses", "target_masses"]).copy()
    targets, predictions = aligned["target_masses"], aligned["pred_masses"]
    pairs = list(zip(targets, predictions, strict=True))
    frame["model"] = model
    frame["aa_matches"] = [mass_aa_match_count(target, prediction) for target, prediction in pairs]
    frame["aa_target"] = targets.map(len)
    frame["aa_predicted"] = predictions.map(len)
    frame["is_correct"] = [mass_peptide_match(target, prediction) for target, prediction in pairs]
    frame["emitted"] = frame["aa_predicted"].gt(0)
    frame["pep_match"] = frame["is_correct"].astype(np.int8)
    frame["pred_nonempty"] = frame["emitted"].astype(np.int8)
    assert not (frame["is_correct"] & ~frame["emitted"]).any()
    return frame


def summarize_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Reduce scored spectra into the benchmark's long-format metric table.

    Parameters
    ----------
    frame : pandas.DataFrame
        Scored predictions with model, dataset and species identities.

    Returns
    -------
    pandas.DataFrame
        Model, dataset, species, metric and value records. Recall retains every
        reference spectrum; precision retains every emitted prediction.
    """
    records = []
    for (model, dataset, species), group in frame.groupby(["model", "dataset", "species"], sort=False):
        arrays = {name: group[name].to_numpy() for name in COUNT_COLUMNS}
        values = _reduce(arrays, np.ones(len(group)))
        records.extend(
            {"model": model, "dataset": dataset, "species": species, "metric": HEADLINE_METRICS[metric], "value": value}
            for metric, value in values.items()
        )
    return pd.DataFrame(records, columns=["model", "dataset", "species", "metric", "value"])


def _configured_path(value: str, parent: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (parent / path).resolve()


def _safe_name(value: str) -> str:
    if not value or value in {".", ".."} or any(character in value for character in ("/", "\\", "\x00")):
        raise ValueError(f"benchmark names must be safe path components: {value!r}")
    return value


def _write_model_scores(root: Path, model: str, frame: pd.DataFrame) -> None:
    directory = root / "psm"
    directory.mkdir(parents=True, exist_ok=True)
    for dataset, group in frame.groupby("dataset", sort=False):
        path = directory / f"{_safe_name(model)}_{_safe_name(dataset)}.csv"
        group.to_csv(path, index=False)
        status = "observed" if "score" in group else "correctness_only"
        path.with_suffix(".status.json").write_text(json.dumps({"status": status}) + "\n")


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


def _write_pooled_groups(
    root: Path, frames: dict[str, pd.DataFrame], settings: dict[str, object], groups: dict[str, dict[str, list[str]]]
) -> None:
    options = {name: settings[name] for name in ("num_replicates", "seed", "chunk_size", "resampling_unit")}
    first = next(iter(frames.values()))
    for dataset, dataset_groups in groups.items():
        available = set(first.loc[first["dataset"].eq(dataset), "species"])
        for name, species in dataset_groups.items():
            if not species or len(species) != len(set(species)) or not set(species) <= available:
                raise ValueError(f"pooled group {dataset}/{name} has an invalid reference cohort")
            selected = {
                model: frame.loc[frame["dataset"].eq(dataset) & frame["species"].isin(species)]
                for model, frame in frames.items()
            }
            prefix = root / "bootstrap" / "regimes" / _safe_name(dataset) / _safe_name(name) / "bootstrap"
            bootstrap_group(selected, prefix, group_name=name, **options)


def run(config_path: Path) -> Path:
    """Score all configured models and write metric, PSM and uncertainty products.

    Parameters
    ----------
    config_path : pathlib.Path
        YAML containing independent ``references``, a ``models`` mapping from
        names to formatted prediction paths, ``output_root`` and explicit
        ``bootstrap`` settings. Relative paths resolve beside this file.
        Optional ``pooled_groups`` maps dataset names to named species cohorts;
        these retain spectrum weighting when estimating pooled performance.

    Returns
    -------
    pathlib.Path
        Root containing the scored products used by the figure workflow.
    """
    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text())
    validate_model_names(config["models"])
    reference_path = _configured_path(config["references"], config_path.parent)
    root = _configured_path(config["output_root"], config_path.parent)
    model_paths = {name: _configured_path(path, config_path.parent) for name, path in config["models"].items()}
    if not model_paths:
        raise ValueError("models must contain at least one formatted prediction input")
    for source in [reference_path, *model_paths.values(), config_path]:
        if source.is_relative_to(root):
            raise ValueError("scored outputs must be outside configured source directories")
    references = load_references(reference_path)
    for name in [*model_paths, *references["dataset"].unique(), *references["species"].unique()]:
        _safe_name(name)
    root.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    log_sink = logger.add(root / "scoring.log")
    try:
        frames = {}
        for model, path in model_paths.items():
            frames[model] = score_predictions(align_predictions(path, references), model)
            _write_model_scores(root, model, frames[model])
            logger.info("Scored {} reference spectra for {}", len(references), model)
        master = pd.concat([summarize_scores(frame) for frame in frames.values()], ignore_index=True)
        master.to_csv(root / "master_table.csv", index=False)
        master.to_parquet(root / "master_table.parquet", index=False)
        _write_uncertainty(root, frames, config["bootstrap"])
        _write_pooled_groups(root, frames, config["bootstrap"], config.get("pooled_groups", {}))
    finally:
        logger.remove(log_sink)
    return root


if __name__ == "__main__":
    typer.run(run)
