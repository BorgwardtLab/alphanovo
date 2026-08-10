#!/usr/bin/env python3
"""Run offline inference/evaluation from a checkpoint."""

import hashlib
from pathlib import Path

import hydra
import pandas as pd
import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.model.distributed import teardown_distributed
from alphanovo.runtime import ModelController
from alphanovo.utils.prediction_speclib_writer import FragmentConfig, export_predictions_as_speclib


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
            files.extend(shards)
        else:
            files.append(path)
    return files


def _source_identity(path: Path) -> dict[str, object]:
    resolved = path.resolve(strict=True)
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "sha256": digest.hexdigest(),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _prediction_source_identities(peak_paths: list[Path]) -> list[dict[str, object]]:
    return [_source_identity(path) for path in _prediction_source_files(peak_paths)]


def _score_population_complete(*, debug_enabled: bool, limit_predict_batches: float | None) -> bool:
    """Return whether inference necessarily covered every prediction batch."""
    if not debug_enabled or limit_predict_batches is None:
        return True
    return isinstance(limit_predict_batches, float) and limit_predict_batches == 1.0


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="inference")
def main(config: DictConfig) -> None:  # noqa: C901
    """
    Main function to run inference.
    """
    logger.info(f"Config: {OmegaConf.to_yaml(config)}")
    _validate_config(config)
    model_controller = ModelController(config)
    peak_paths, name = _resolve_peak_paths(config.inference.peak_path)
    source_identities = _prediction_source_identities(peak_paths)
    results = model_controller.evaluate(peak_paths, name=name)
    teardown_distributed()

    # Only rank 0 receives results; other ranks exit after prediction gathering.
    if results is None:
        return
    if _prediction_source_identities(peak_paths) != source_identities:
        raise RuntimeError("prediction source files changed while inference was running")

    alphabet = model_controller.model.alphabet

    results.predictions["peptide_prediction_detokenized"] = results.predictions["peptide_prediction"].apply(
        lambda x: alphabet.decode(torch.tensor(x), remove_special_tokens=True)
    )
    results.predictions["peptide_prediction_detokenized_unmodified"] = results.predictions["peptide_prediction"].apply(
        lambda x: alphabet.decode(torch.tensor(x), remove_special_tokens=True, remove_modifications=True)
    )

    # Persist the decode before enriching it. Decoding is the expensive half -- an hour of GPU for
    # a large run at ten candidates per spectrum -- while the speclib export is minutes of pandas
    # and alphabase. Writing here means an export failure costs the export, not the decode, and the
    # final save below rewrites this file with the bag columns added.
    results.save(Path(config.inference.output_path))

    # Export speclib to compute sequence_with_bags
    if config.inference.save_speclib:
        if model_controller.datamodule is None or model_controller.datamodule.test_dataset is None:
            raise RuntimeError("Test dataset is not initialized; cannot export SpecLib.")
        speclib_path = Path(config.inference.output_path) / f"{results.name}.hdf"
        _, enriched = export_predictions_as_speclib(
            results=results,
            alphabet=alphabet,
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
        if enriched is not None:
            key_columns = ["spec_idx"]
            if "beam_rank" in results.predictions.columns and "beam_rank" in enriched.precursor_df.columns:
                key_columns.append("beam_rank")
            enrichment = enriched.precursor_df[[*key_columns, "sequence_with_bags", "fragment_resolved_sequence"]]
            if enrichment.duplicated(key_columns).any():
                raise ValueError(f"Fragment-derived prediction keys are not unique: {key_columns}")
            lookup = enrichment.set_index(key_columns)
            if len(key_columns) == 1:
                prediction_keys = pd.Index(results.predictions[key_columns[0]], name=key_columns[0])
            else:
                prediction_keys = pd.MultiIndex.from_frame(results.predictions[key_columns])
            for column in ("sequence_with_bags", "fragment_resolved_sequence"):
                results.predictions[column] = lookup[column].reindex(prediction_keys).to_numpy()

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
    score_population_complete = (
        inference_batches_complete
        and rank_zero_count == expected_spec_idx_count
        and results.predictions["spec_idx"].nunique() == expected_spec_idx_count
    )
    results.predictions["score_population_complete"] = score_population_complete
    results.save(Path(config.inference.output_path))


if __name__ == "__main__":
    main()
