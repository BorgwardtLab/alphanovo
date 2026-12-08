"""Discover ablation inputs and validate completed inference outputs."""

from pathlib import Path

from omegaconf import DictConfig

from alphanovo.tokenizers import Alphabet
from experiments.ablations.isolation_window.analysis import score_rows
from experiments.ablations.prediction_inputs import align_prediction_rows, prediction_rows, source_references


def dataset_inputs(dataset: dict) -> dict:
    """Describe the source files resolved by the inference entry point.

    Parameters
    ----------
    dataset : dict
        Source dataset with ``name``, ``path`` and ``dataset_type``.

    Returns
    -------
    dict
        Dataset fields with resolved source file paths.
    """
    path = Path(dataset["path"])
    if path.is_file():
        files = [path]
    else:
        files = sorted(path.glob("*.hdf"))
        if not files:
            for candidate in [path, *(path / split for split in ("validation", "test", "train"))]:
                files = sorted(candidate.glob("data-*-of-*.arrow"))
                if files:
                    files.append(candidate.parent / "dataset_info.json")
                    break
    if not files:
        raise FileNotFoundError(f"No HDF or Arrow input found for {dataset['name']}: {path}")
    return {**dataset, "files": [str(file) for file in files]}


def validate_inference_outputs(config: DictConfig, alphabet: Alphabet, repository: Path) -> dict:
    """Check candidate outputs against the configured source spectra and labels.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Resolved inference configuration.
    alphabet : Alphabet
        Vocabulary restored from the selected checkpoint.
    repository : pathlib.Path
        Working directory used to resolve inference input and output paths.

    Returns
    -------
    dict
        Source and prediction counts and top-ranked correctness. Debug runs
        with a prediction-batch limit validate their selected source subset.
    """
    source_path = (repository / Path(config.inference.peak_path).expanduser()).resolve()
    output_path = (repository / Path(config.inference.output_path).expanduser()).resolve()
    dataset = dataset_inputs(
        {"name": source_path.stem, "path": str(source_path), "dataset_type": config.data.dataset_type}
    )
    expected_candidates = 1 if config.model.prediction_method == "greedy" else config.model.num_return_sequences
    rows, predictions_path = prediction_rows(output_path, expected_candidates=expected_candidates)
    _backbones, references = source_references(dataset, alphabet)
    limited = config.debug.enable and config.debug.limit_predict_batches is not None
    order = sorted(int(row["spec_idx"]) for row in rows) if limited else sorted(references)
    if limited and not set(order).issubset(references):
        raise ValueError(f"Prediction/reference spectrum coverage differs: {dataset['name']}")
    rows = align_prediction_rows(rows, order, dataset["name"])
    scores, emitted, correct = score_rows(rows, alphabet, references)
    correct_retained = correct & (scores >= 0)
    return {
        "source": str(source_path),
        "predictions": predictions_path,
        "coverage": "debug_subset" if limited else "complete",
        "source_spectra": len(references),
        "predicted_spectra": len(rows),
        "candidates_per_spectrum": expected_candidates,
        "candidate_rows": len(rows) * expected_candidates,
        "emitted_spectra": int(emitted.sum()),
        "correct_score_ge_zero": int(correct_retained.sum()),
        "recall_score_ge_zero": float(correct_retained.mean()),
    }
