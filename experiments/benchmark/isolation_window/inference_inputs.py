"""Read configured paired inference inputs without authenticating artifacts."""

import json
from pathlib import Path

from omegaconf import OmegaConf


def _resolve_input(path: str | Path, directory: Path) -> Path:
    """Resolve an input relative to the configuration that declares it."""
    path = Path(path).expanduser()
    return (path if path.is_absolute() else directory / path).resolve()


def load_datasets(manifest: Path) -> dict:
    """Load explicit dataset paths relative to their configuration file.

    Parameters
    ----------
    manifest : pathlib.Path
        JSON configuration whose relative paths use its parent directory.

    Returns
    -------
    dict
        Configuration with absolute dataset paths and unique names.
    """
    record = json.loads(manifest.read_text())
    directory = manifest.resolve().parent
    names = [dataset["name"] for dataset in record["datasets"]]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Declare nonempty, unique dataset names.")
    for dataset in record["datasets"]:
        dataset["path"] = str(_resolve_input(dataset["path"], directory))
        dataset["files"] = [str(_resolve_input(path, directory)) for path in dataset["files"]]
        if not dataset["files"]:
            raise ValueError(f"No source files declared for {dataset['name']}")
    return record


def load_inputs(manifest: Path) -> dict:
    """Load the configured checkpoint and both modes' YAML and prediction paths.

    Parameters
    ----------
    manifest : pathlib.Path
        JSON configuration with paths relative to its parent directory.

    Returns
    -------
    dict
        Paired input configuration with absolute paths.
    """
    record = load_datasets(manifest)
    directory = manifest.resolve().parent
    record["checkpoint"] = str(_resolve_input(record["checkpoint"], directory))
    names = [dataset["name"] for dataset in record["datasets"]]
    for job in record["jobs"]:
        if job["dataset"] not in names or job["mode"] not in {"ppm", "window"}:
            raise ValueError("Each inference job requires a declared dataset and precursor mode.")
        for name in ("config", "predictions"):
            job[name] = str(_resolve_input(job[name], directory))
    return record


def validate_output_root(path: Path, datasets: list[dict]) -> Path:
    """Reject writes beneath the explicitly declared source datasets.

    Parameters
    ----------
    path : pathlib.Path
        Proposed output directory, resolved through symbolic links.
    datasets : list of dict
        Source datasets with explicit paths.

    Returns
    -------
    pathlib.Path
        Output directory outside source storage.
    """
    resolved = path.resolve()
    for dataset in datasets:
        source = Path(dataset["path"]).resolve()
        source_root = source if source.is_dir() else source.parent
        if resolved.is_relative_to(source_root):
            raise ValueError(f"Input source data is read-only: {source_root}")
    return resolved


def inference_config(record: dict, job: dict) -> dict:
    """Read the selected inference settings and check the paired intervention.

    Parameters
    ----------
    record : dict
        Explicit checkpoint and source dataset configuration.
    job : dict
        Dataset, precursor mode, inference YAML and prediction CSV paths.

    Returns
    -------
    dict
        Resolved settings for complete metric-enabled inference.
    """
    path = Path(job["config"])
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    dataset = next(item for item in record["datasets"] if item["name"] == job["dataset"])
    inference = config["inference"]
    if _resolve_input(inference["model"]["checkpoint"], path.parent) != Path(record["checkpoint"]):
        raise ValueError("Paired inference must use the configured checkpoint.")
    if _resolve_input(inference["peak_path"], path.parent) != Path(dataset["path"]):
        raise ValueError("Inference settings name a different source dataset.")
    if inference["precursor_match_mode"] != job["mode"]:
        raise ValueError("Inference settings use a different precursor mode.")
    if config["debug"]["enable"] or not inference["compute_metrics"]:
        raise ValueError("Comparison requires full metric-enabled inference.")
    return config
