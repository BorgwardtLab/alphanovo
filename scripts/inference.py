#!/usr/bin/env python3
"""Run offline inference/evaluation from a checkpoint."""

from collections.abc import Callable, Mapping
from pathlib import Path

import hydra
import pandas as pd
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.model.distributed import teardown_distributed
from alphanovo.runtime import ModelController, resolve_inference_checkpoint_path
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import Results, atomic_csv
from alphanovo.utils.prediction_provenance import (
    PREDICTION_PROVENANCE_SCHEMA,
    canonical_json_digest,
    content_file_identity,
    inference_implementation_manifest,
    publish_prediction_csv,
)
from alphanovo.utils.prediction_speclib_writer import (
    ALPHABASE_MAX_PEPTIDE_LENGTH,
    export_predictions_as_speclib,
)
from alphanovo.utils.spectral_evidence import FragmentConfig


def _validate_config(config: DictConfig) -> None:
    """Validate that required inference config fields are set."""
    if config.inference.model.checkpoint is None:
        raise ValueError(
            "Checkpoint is required for inference, add it with python inference.py inference.model.checkpoint=..."
        )
    if config.inference.peak_path is None:
        raise ValueError("Peak path is required for inference, add it with python inference.py inference.peak_path=...")
    if config.inference.output_path is None:
        raise ValueError(
            "Output path is required for inference, add it with python inference.py inference.output_path=..."
        )


def _resolve_peak_paths(peak_path: str) -> tuple[list[Path], str]:
    """Resolve inference inputs from either HDF files or Arrow split directories."""
    path = Path(peak_path)
    if path.is_dir():
        hdf_files = sorted(path.glob("*.hdf"))
        if hdf_files:
            return hdf_files, path.stem

        arrow_shards = sorted(path.glob("data-*-of-*.arrow"))
        if arrow_shards:
            return [path], path.stem

        for split_name in ("validation", "test", "train"):
            split_dir = path / split_name
            split_arrows = sorted(split_dir.glob("data-*-of-*.arrow"))
            if split_arrows:
                return [split_dir], path.stem

        raise FileNotFoundError(f"No HDF files or Arrow shards found in {path}")

    return [path], path.stem


def _prediction_source_files(peak_paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in peak_paths:
        if path.is_dir():
            shards = sorted(path.glob("data-*-of-*.arrow"))
            if not shards:
                raise FileNotFoundError(f"No Arrow shards found in prediction source {path}")
            metadata = path.parent / "dataset_info.json"
            if not metadata.is_file():
                raise FileNotFoundError(f"Arrow prediction source requires metadata: {metadata}")
            files.append(metadata)
            files.extend(shards)
        else:
            files.append(path)
    return files


def _prediction_source_identities(peak_paths: list[Path]) -> list[dict[str, object]]:
    return [content_file_identity(path) for path in _prediction_source_files(peak_paths)]


def _context_file_identity(config: DictConfig) -> dict[str, object] | None:
    """Identify the context vectors that affect inference, when enabled."""
    if not config.model.context_conditioning.enabled:
        return None
    if config.data.context_path is None:
        raise ValueError("data.context_path is required when model.context_conditioning.enabled is true")
    return content_file_identity(config.data.context_path)


def _score_generation_config(resolved: Mapping[str, object]) -> dict[str, object]:
    """Select configuration that can change candidates, scores, or fragment-derived bags."""
    required_groups = ("model", "preprocessing", "inference", "data", "loaders", "debug", "compute", "training")
    groups: dict[str, dict[str, object]] = {}
    for name in required_groups:
        value = resolved.get(name)
        if not isinstance(value, dict):
            raise TypeError(f"resolved inference configuration group {name!r} must be a mapping")
        groups[name] = value
    inference = {
        key: value
        for key, value in groups["inference"].items()
        if key not in {"model", "peak_path", "output_path", "compute_metrics"}
    }
    data = {"dataset_type": groups["data"].get("dataset_type")}
    loaders = {"is_preprocessed": groups["loaders"].get("is_preprocessed")}
    training = {key: value for key, value in groups["training"].items() if key != "resume_from_checkpoint"}
    checkpoint = training.get("checkpoint")
    if checkpoint is not None:
        if not isinstance(checkpoint, dict):
            raise TypeError("resolved training checkpoint configuration must be a mapping")
        training["checkpoint"] = {key: value for key, value in checkpoint.items() if key != "model_save_folder_path"}
    return {
        "model": groups["model"],
        "preprocessing": groups["preprocessing"],
        "inference": inference,
        "data": data,
        "loaders": loaders,
        "debug": groups["debug"],
        "compute": groups["compute"],
        "training": training,
    }


def _prediction_provenance_payload(
    config: DictConfig,
    *,
    source_identities: list[dict[str, object]],
    checkpoint_identity: Mapping[str, object],
    context_identity: Mapping[str, object] | None,
    implementation_manifest: Mapping[str, object],
) -> dict[str, object]:
    """Build provenance fields for one final prediction CSV."""
    resolved_config = OmegaConf.to_container(config, resolve=True, enum_to_str=True)
    if not isinstance(resolved_config, dict):
        raise TypeError("resolved inference configuration must be a mapping")
    score_config = _score_generation_config(resolved_config)
    score_config["data"]["context_sha256"] = context_identity["sha256"] if context_identity is not None else None
    return {
        "schema": PREDICTION_PROVENANCE_SCHEMA,
        "checkpoint": dict(checkpoint_identity),
        "resolved_config": resolved_config,
        "score_generation_config": score_config,
        "score_generation_config_sha256": canonical_json_digest(score_config),
        "source_inputs": source_identities,
        "generation_implementation_manifest": dict(implementation_manifest),
    }


def _require_generation_snapshot(  # noqa: PLR0913
    config: DictConfig,
    *,
    peak_paths: list[Path],
    source_identities: list[dict[str, object]],
    checkpoint_path: Path,
    checkpoint_identity: Mapping[str, object],
    context_identity: Mapping[str, object] | None,
    implementation_manifest: Mapping[str, object],
    provenance: Mapping[str, object],
) -> None:
    if _prediction_source_identities(peak_paths) != source_identities:
        raise RuntimeError("prediction source files changed while inference was running")
    if content_file_identity(checkpoint_path) != checkpoint_identity:
        raise RuntimeError("prediction checkpoint changed while inference was running")
    if _context_file_identity(config) != context_identity:
        raise RuntimeError("prediction context file changed while inference was running")
    if inference_implementation_manifest() != implementation_manifest:
        raise RuntimeError("inference implementation changed while inference was running")
    observed_provenance = _prediction_provenance_payload(
        config,
        source_identities=source_identities,
        checkpoint_identity=checkpoint_identity,
        context_identity=context_identity,
        implementation_manifest=implementation_manifest,
    )
    if observed_provenance != provenance:
        raise RuntimeError("inference configuration changed while inference was running")


def _score_population_complete(*, debug_enabled: bool, limit_predict_batches: float | None) -> bool:
    """Return whether inference necessarily covered every prediction batch."""
    if not debug_enabled or limit_predict_batches is None:
        return True
    return isinstance(limit_predict_batches, float) and limit_predict_batches == 1.0


def _fragment_exportable_mask(predictions: pd.DataFrame) -> pd.Series:
    sequence_column = "peptide_prediction_detokenized_unmodified"
    if sequence_column not in predictions:
        raise ValueError(f"Predictions are missing {sequence_column!r}")
    sequences = predictions[sequence_column]
    if sequences.isna().any() or not sequences.map(lambda value: isinstance(value, str)).all():
        raise ValueError("Predictions contain invalid unmodified peptide sequences")
    return sequences.str.len().between(1, ALPHABASE_MAX_PEPTIDE_LENGTH)


def _fragment_key_indexes(
    predictions: pd.DataFrame,
    enrichment: pd.DataFrame,
) -> tuple[list[str], pd.Index, pd.Index]:
    prediction_has_beam = "beam_rank" in predictions.columns
    if prediction_has_beam != ("beam_rank" in enrichment.columns):
        raise ValueError("Fragment enrichment beam-rank identity does not match predictions")
    key_columns = ["spec_idx", *(["beam_rank"] if prediction_has_beam else [])]
    for label, frame in (("Prediction", predictions), ("Fragment-derived prediction", enrichment)):
        if frame.duplicated(key_columns).any():
            raise ValueError(f"{label} row keys are not unique: {key_columns}")
    if prediction_has_beam:
        return (
            key_columns,
            pd.MultiIndex.from_frame(predictions[key_columns]),
            pd.MultiIndex.from_frame(enrichment[key_columns]),
        )
    return (
        key_columns,
        pd.Index(predictions["spec_idx"], name="spec_idx"),
        pd.Index(enrichment["spec_idx"], name="spec_idx"),
    )


def _attach_fragment_annotations(predictions: pd.DataFrame, enrichment: pd.DataFrame | None) -> None:
    """Attach fragment annotations by exact prediction-row identity."""
    annotation_columns = ("sequence_with_bags", "fragment_resolved_sequence")
    exportable = _fragment_exportable_mask(predictions)
    if enrichment is None:
        if exportable.any():
            raise ValueError("SpecLib export produced no fragment annotations for exportable predictions")
        for column in annotation_columns:
            predictions[column] = pd.Series(pd.NA, index=predictions.index, dtype="string")
        return

    missing_columns = set(annotation_columns) - set(enrichment.columns)
    if missing_columns:
        raise ValueError(f"Fragment enrichment is missing annotation columns: {sorted(missing_columns)}")
    key_columns, prediction_keys, enrichment_keys = _fragment_key_indexes(predictions, enrichment)
    missing_keys = prediction_keys.difference(enrichment_keys)
    expected_missing = prediction_keys[~exportable.to_numpy()]
    unexpected_missing = missing_keys.difference(expected_missing)
    unexportable_present = expected_missing.difference(missing_keys)
    extra_keys = enrichment_keys.difference(prediction_keys)
    if len(unexpected_missing) or len(unexportable_present) or len(extra_keys):
        raise ValueError(
            "Fragment enrichment keys do not match prediction keys: "
            f"{len(unexpected_missing)} unexpected missing, "
            f"{len(unexportable_present)} unexportable present, {len(extra_keys)} extra"
        )
    lookup = enrichment.set_index(key_columns)
    for column in annotation_columns:
        values = lookup[column].reindex(prediction_keys)
        if values[exportable.to_numpy()].isna().any():
            raise ValueError(f"Fragment enrichment column {column!r} contains missing annotations")
        predictions[column] = values.to_numpy(copy=False)


def _annotate_predictions(results: Results, alphabet: Alphabet) -> None:
    modified: list[str] = []
    bare: list[str] = []
    mods: list[str] = []
    mod_sites: list[str] = []
    for tokens in results.predictions["peptide_prediction"]:
        modified_sequence, bare_sequence, row_mods, row_mod_sites = alphabet.tokens_to_prediction_annotations(tokens)
        modified.append(modified_sequence)
        bare.append(bare_sequence)
        mods.append(row_mods)
        mod_sites.append(row_mod_sites)
    results.predictions["peptide_prediction_detokenized"] = modified
    results.predictions["peptide_prediction_detokenized_unmodified"] = bare
    results.predictions["_prediction_mods"] = mods
    results.predictions["_prediction_mod_sites"] = mod_sites


def _export_fragment_annotations(config: DictConfig, model_controller: ModelController, results: Results) -> None:
    if not config.inference.save_speclib:
        return
    if model_controller.datamodule is None or model_controller.datamodule.test_dataset is None:
        raise RuntimeError("Test dataset is not initialized; cannot export SpecLib.")
    speclib_path = Path(config.inference.output_path) / f"{results.name}.hdf"
    _, enriched = export_predictions_as_speclib(
        results=results,
        alphabet=model_controller.model.alphabet,
        dataset=model_controller.datamodule.test_dataset,
        output_path=speclib_path,
        fragment_config=FragmentConfig(
            precursor_mass_tol=float(config.inference.precursor_mass_tol),
            precursor_match_mode=str(config.inference.precursor_match_mode),
            isotope_error_range=(
                int(config.inference.isotope_error_range[0]),
                int(config.inference.isotope_error_range[1]),
            ),
        ),
    )
    _attach_fragment_annotations(
        results.predictions,
        None if enriched is None else enriched.precursor_df,
    )


def _certify_score_population(config: DictConfig, model_controller: ModelController, results: Results) -> None:
    if model_controller.datamodule is None or model_controller.datamodule.test_dataset is None:
        raise RuntimeError("Test dataset is not initialized; cannot certify prediction completeness.")
    expected_spec_idx_count = len(model_controller.datamodule.test_dataset)
    inference_batches_complete = _score_population_complete(
        debug_enabled=bool(config.debug.enable),
        limit_predict_batches=config.debug.limit_predict_batches,
    )
    rank_zero_count = (
        int(pd.to_numeric(results.predictions["beam_rank"], errors="raise").eq(0).sum())
        if "beam_rank" in results.predictions
        else len(results.predictions)
    )
    results.predictions["score_population_complete"] = (
        inference_batches_complete
        and rank_zero_count == expected_spec_idx_count
        and results.predictions["spec_idx"].nunique() == expected_spec_idx_count
    )


def _publish_results(
    config: DictConfig,
    results: Results,
    provenance: Mapping[str, object],
    before_commit: Callable[[], None],
) -> Path:
    output_path = Path(config.inference.output_path)
    results.predictions.drop(columns=["_prediction_mods", "_prediction_mod_sites"], inplace=True)
    prediction_path = output_path / f"{results.name}_predictions.csv"
    return publish_prediction_csv(
        results.predictions,
        prediction_path,
        provenance,
        before_commit=before_commit,
    )


def run_inference(
    config: DictConfig,
    *,
    controller_factory: Callable[[DictConfig], ModelController] = ModelController,
) -> Path | None:
    """Run inference and publish a provenance-bound prediction CSV.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Resolved Hydra inference configuration.
    controller_factory : collections.abc.Callable, optional
        Model-controller constructor. Injection supports orchestration tests.

    Returns
    -------
    pathlib.Path or None
        Provenance path on rank zero, otherwise ``None``.
    """
    _validate_config(config)
    peak_paths, name = _resolve_peak_paths(config.inference.peak_path)
    source_identities = _prediction_source_identities(peak_paths)
    checkpoint_path = resolve_inference_checkpoint_path(config.inference.model.checkpoint)
    checkpoint_identity = content_file_identity(checkpoint_path)
    context_identity = _context_file_identity(config)
    implementation_manifest = inference_implementation_manifest()
    provenance = _prediction_provenance_payload(
        config,
        source_identities=source_identities,
        checkpoint_identity=checkpoint_identity,
        context_identity=context_identity,
        implementation_manifest=implementation_manifest,
    )

    def require_generation_snapshot() -> None:
        _require_generation_snapshot(
            config,
            peak_paths=peak_paths,
            source_identities=source_identities,
            checkpoint_path=checkpoint_path,
            checkpoint_identity=checkpoint_identity,
            context_identity=context_identity,
            implementation_manifest=implementation_manifest,
            provenance=provenance,
        )

    model_controller = controller_factory(config)
    results = model_controller.evaluate(peak_paths, name=name, checkpoint_path=checkpoint_path)
    teardown_distributed()
    if results is None:
        return None
    require_generation_snapshot()
    _annotate_predictions(results, model_controller.model.alphabet)
    _export_fragment_annotations(config, model_controller, results)
    _certify_score_population(config, model_controller, results)
    if results.metrics_df is not None:
        output_path = Path(config.inference.output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        atomic_csv(results.metrics_df, output_path / f"{results.name}_metrics.csv", index=True)
    return _publish_results(config, results, provenance, require_generation_snapshot)


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="inference")
def main(config: DictConfig) -> None:
    """Run the Hydra inference adapter.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Resolved inference configuration.
    """
    logger.info(f"Config: {OmegaConf.to_yaml(config)}")
    run_inference(config)


if __name__ == "__main__":
    main()
