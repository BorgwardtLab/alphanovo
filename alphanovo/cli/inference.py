"""Run offline inference/evaluation from a checkpoint.

Installed as the ``alphanovo-inference`` command.
"""

from pathlib import Path

import hydra
import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from omegaconf import DictConfig, OmegaConf

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.dataset.dataset import BaseSpectraDataset, InMemoryDataset
from alphanovo.model.distributed import teardown_distributed
from alphanovo.runtime import ModelController
from alphanovo.runtime.mixins import DATASET_METRIC_COLUMNS
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_CALIBRATED_SCORE,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    format_metrics,
)
from alphanovo.utils.prediction_speclib_writer import (
    SpecLibWriter,
    annotate_predictions,
    attach_annotations,
    decode_prediction_table,
)
from alphanovo.utils.spectrum_inputs import check_inference_inputs, resolve_spectrum_inputs
from alphanovo.utils.window_metadata import validate_precursor_match_mode

# The Hydra configs: config/ of a source checkout, reached through the alphanovo/config symlink,
# or the copy that ships inside the installed package.
CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
CONFIDENT_SCORE_MIN = 0.9


def _validate_config(config: DictConfig) -> None:
    """Validate that required inference config fields are set."""
    if config.inference.model.checkpoint is None:
        raise ValueError("Checkpoint is required for inference, add it with inference.model.checkpoint=...")
    if not Path(config.inference.model.checkpoint).is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {config.inference.model.checkpoint}")
    if config.inference.peak_path is None:
        raise ValueError("Peak path is required for inference, add it with inference.peak_path=...")
    if config.inference.output_path is None:
        raise ValueError("Output path is required for inference, add it with inference.output_path=...")
    validate_precursor_match_mode(config.inference.precursor_match_mode)
    limit = config.data.limit_loaded_files
    if limit is not None and limit < 1:
        raise ValueError(f"data.limit_loaded_files must be null or at least 1, got {limit}.")


def _annotate_block(
    block: pd.DataFrame, config: DictConfig, alphabet: Alphabet, speclib_flat: SpecLibFlat | None
) -> tuple[pd.DataFrame, SpecLibFlat | None]:
    """Attach decoded peptides and, with spectra in memory, fragment annotations to one block of predictions."""
    decoded = decode_prediction_table(block, alphabet)
    block[PREDICTION_COLUMN_PEPTIDE_MODIFIED] = decoded[PREDICTION_COLUMN_PEPTIDE_MODIFIED]
    block[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED] = decoded["sequence"]
    if speclib_flat is None:
        return block, None
    annotations, library = annotate_predictions(
        predictions=block,
        decoded=decoded,
        speclib_flat=speclib_flat,
        workers=config.inference.annotation_workers,
        build_speclib=config.inference.save_speclib,
    )
    return attach_annotations(block, annotations), library


def _source_spectra(test_dataset: BaseSpectraDataset, config: DictConfig) -> SpecLibFlat | None:
    """Return the spectra that annotation matches against, or None for datasets that keep no spectrum table."""
    if isinstance(test_dataset, InMemoryDataset):
        return test_dataset.speclib_flat
    if config.inference.save_speclib:
        raise TypeError(
            f"inference.save_speclib needs the spectra in memory (HDF input); got {type(test_dataset).__name__}."
        )
    logger.warning(
        f"{type(test_dataset).__name__} keeps no spectrum table, so {PREDICTION_COLUMN_BAGS} and the precursor "
        "metrics are not computed; extend_fasta --require-full-coverage cannot use this output."
    )
    return None


def _log_summary(spectrum_count: int, confident_count: int | None, csv_path: Path) -> None:
    """Report the sequenced spectra, how many have a confident best candidate, and where the results are."""
    if confident_count is None:
        confidence = "no calibrated_score, because the checkpoint has no confidence head"
    else:
        confidence = f"{confident_count} with a best candidate of calibrated_score >= {CONFIDENT_SCORE_MIN}"
    logger.info(f"Sequenced {spectrum_count} spectra, {confidence}. Results: {csv_path.resolve()}")


@hydra.main(version_base="1.3", config_path=str(CONFIG_DIR), config_name="inference")
def main(config: DictConfig) -> None:
    """
    Main function to run inference.

    Predictions are decoded, annotated and written to the CSV and HDF in blocks of
    ``inference.export_block_spectra`` spectra, so that memory after decoding
    holds one block of prediction lists and annotated spectra. The CSV does not depend on
    the block size, and the HDF holds the same candidates and fragments.
    """
    _validate_config(config)
    output_path = Path(config.inference.output_path)
    peak_paths, name, read_from_spectrum_files = resolve_spectrum_inputs(
        config.inference.peak_path,
        output_path / "spectra",
        mgf_spec_idx_by_position=config.inference.mgf_spec_idx_by_position,
    )
    if read_from_spectrum_files and config.data.dataset_type != "in_memory":
        logger.info(f"Spectrum files load in memory: data.dataset_type={config.data.dataset_type} -> in_memory")
        config.data.dataset_type = "in_memory"
    peak_paths = check_inference_inputs(config, peak_paths)
    model_controller = ModelController(config)
    logger.info(f"Config: {OmegaConf.to_yaml(config)}")
    model_controller.prepare_inference()
    predictions, _ = model_controller.predict_prepared(peak_paths)
    teardown_distributed()

    # Only rank 0 receives predictions; other ranks exit after prediction gathering.
    if not predictions:
        return

    if model_controller.datamodule is None or model_controller.datamodule.test_dataset is None:
        raise RuntimeError("Test dataset is not initialized.")
    speclib_flat = _source_spectra(model_controller.datamodule.test_dataset, config)
    output_path.mkdir(parents=True, exist_ok=True)
    speclib_writer = SpecLibWriter(output_path / f"{name}.hdf")
    top_beams = []
    spectrum_count = 0
    confident_count = None
    csv_path = output_path / f"{name}_predictions.csv"
    with csv_path.open("w", newline="") as csv_file:
        for index, block in enumerate(model_controller.prediction_blocks(predictions)):
            annotated, block_library = _annotate_block(block, config, model_controller.model.alphabet, speclib_flat)
            if block_library is not None:
                speclib_writer.write(block_library)
            best = annotated[annotated["beam_rank"] == 0]
            spectrum_count += len(best)
            if PREDICTION_COLUMN_CALIBRATED_SCORE in best:
                confident = best[PREDICTION_COLUMN_CALIBRATED_SCORE] >= CONFIDENT_SCORE_MIN
                confident_count = (confident_count or 0) + int(confident.sum())
            if config.inference.compute_metrics:
                top_beams.append(best[best.columns.intersection(DATASET_METRIC_COLUMNS)])
            annotated.to_csv(csv_file, header=index == 0, index=False)
            del block, annotated, best, block_library

    if top_beams:
        metrics = model_controller.compute_dataset_metrics(pd.concat(top_beams, ignore_index=True))
        format_metrics(metrics).to_csv(output_path / f"{name}_metrics.csv")
    _log_summary(spectrum_count, confident_count, csv_path)


if __name__ == "__main__":
    main()
