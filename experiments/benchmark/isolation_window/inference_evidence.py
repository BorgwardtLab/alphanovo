"""Validate the saved evidence consumed by isolation-window comparisons.

Adapted from AlphaNovo ``inference.run`` identity/output validation and
``figures.data._completed_job``. Kept local to avoid importing campaign launchers.
https://github.com/MannLabs/alphanovo/blob/35a2c0d2a8d2265bfd7471daebb98f4388bdb3dc/experiments/ablations/inference/run.py
https://github.com/MannLabs/alphanovo/blob/35a2c0d2a8d2265bfd7471daebb98f4388bdb3dc/experiments/ablations/figures/data.py
"""

import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf


def validate_output_root(path: Path, datasets: list[dict]) -> Path:
    """Reject writes beneath the explicitly declared source datasets.

    Parameters
    ----------
    path : pathlib.Path
        Proposed artifact directory, resolved through symbolic links.
    datasets : list of dict
        Manifested source datasets with explicit paths.

    Returns
    -------
    pathlib.Path
        Resolved artifact directory outside all source directories.
    """
    resolved = path.resolve()
    for dataset in datasets:
        source = Path(dataset["path"]).resolve()
        source_root = source if source.is_dir() else source.parent
        if resolved.is_relative_to(source_root):
            raise ValueError(f"Input source data is read-only: {source_root}")
    return resolved


def file_provenance(path: Path) -> dict:
    """Record a file identity without reading model or spectrum payloads.

    Parameters
    ----------
    path : pathlib.Path
        Declared source file.

    Returns
    -------
    dict
        Path and availability, plus size and modification time when present.
    """
    if not path.is_file():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    return {"path": str(path), "exists": True, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def dataset_provenance(dataset: dict) -> dict:
    """Record the HDF or Arrow files the inference entry point resolves.

    Parameters
    ----------
    dataset : dict
        Dataset path and declared in-memory or streaming loader type.

    Returns
    -------
    dict
        Dataset declaration with the ordered source file identities.
    """
    path = Path(dataset["path"])
    if path.is_file():
        files = [path]
        dataset_type = "in_memory"
    else:
        files = sorted(path.glob("*.hdf"))
        dataset_type = "in_memory"
        if not files:
            dataset_type = "streaming"
            for candidate in [path, *(path / split for split in ("validation", "test", "train"))]:
                files = sorted(candidate.glob("data-*-of-*.arrow"))
                if files:
                    files.append(candidate.parent / "dataset_info.json")
                    break
    if not files or any(not file.is_file() for file in files):
        raise FileNotFoundError(f"No complete HDF or Arrow input found for {dataset['name']}: {path}")
    if dataset["dataset_type"] != dataset_type:
        raise ValueError(f"Dataset {dataset['name']} resolves to {dataset_type}, not {dataset['dataset_type']}.")
    return {**dataset, "files": [file_provenance(file) for file in files]}


def verify_input_identity(record: dict, job: dict) -> dict:
    """Require the checkpoint and spectrum inputs bound by the saved manifest.

    Parameters
    ----------
    record : dict
        Inference manifest with checkpoint and source file identities.
    job : dict
        Saved inference job identifying its checkpoint variant and dataset.

    Returns
    -------
    dict
        Dataset whose current file identities match the manifest.
    """
    checkpoint = record["checkpoints"][job["variant"]]
    if not checkpoint["exists"]:
        raise FileNotFoundError(f"Checkpoint was not ready at planning time; create a new plan: {job['variant']}")
    dataset = next(dataset for dataset in record["datasets"] if dataset["name"] == job["dataset"])
    for identity in [checkpoint, *dataset["files"]]:
        if file_provenance(Path(identity["path"])) != identity:
            raise ValueError(f"Paired input changed since planning; create a new plan: {identity['path']}")
    if dataset_provenance(dataset)["files"] != dataset["files"]:
        raise ValueError(f"Paired input files changed since planning; create a new plan: {dataset['path']}")
    return dataset


def completed_job(record: dict, job: dict) -> dict:
    """Verify successful inference against its saved inputs and configuration.

    Parameters
    ----------
    record : dict
        Inference manifest with datasets and checkpoint identities.
    job : dict
        Saved inference job with destination and configuration digest.

    Returns
    -------
    dict
        Resolved configuration for the complete metric-enabled inference job.
    """
    directory = Path(job["destination"])
    config_text = (directory / "config.yaml").read_text()
    if hashlib.sha256(config_text.encode()).hexdigest() != job["config_sha256"]:
        raise ValueError(f"Evaluation configuration changed: {directory}")
    execution = json.loads((directory / "execution.json").read_text())
    dataset = next(item for item in record["datasets"] if item["name"] == job["dataset"])
    if (
        execution["returncode"] != 0
        or execution["checkpoint"] != record["checkpoints"][job["variant"]]
        or execution["dataset"] != dataset
        or execution["config_sha256"] != job["config_sha256"]
    ):
        raise ValueError(f"Incomplete or mismatched evaluation evidence: {directory}")
    config = OmegaConf.to_container(OmegaConf.create(config_text), resolve=True)
    if (
        config["ablation"]["name"] != job["variant"]
        or config["inference_ablation"]["name"] != job["profile"]
        or config["inference"]["model"]["checkpoint"] != record["checkpoints"][job["variant"]]["path"]
        or config["inference"]["peak_path"] != dataset["path"]
        or config["inference"]["output_path"] != str(directory / "results")
    ):
        raise ValueError(f"Evaluation configuration does not match its declared inputs: {directory}")
    if config["debug"]["enable"] or not config["inference"]["compute_metrics"]:
        raise ValueError(f"Comparison requires full metric-enabled inference: {directory}")
    return config
