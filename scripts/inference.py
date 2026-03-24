#!/usr/bin/env python3
"""
Minimal working example for inference.

"""

from pathlib import Path

import h5py
import hydra
import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.model.distributed import teardown_distributed
from alphanovo.runtime import ModelController
from alphanovo.utils.prediction_speclib_writer import export_predictions_as_speclib
from alphanovo.utils.winnow_exporter import inference_output_to_winnow_df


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


def build_spectrum_id_mapping(hdf_files: list[Path]) -> dict[int, str]:
    """Build mapping from spec_idx to spectrum_id for Winnow export.

    Parameters
    ----------
    hdf_files : list[Path]
        List of HDF files containing spectral data.

    Returns
    -------
    dict[int, str]
        Mapping from spec_idx to spectrum_id string (format: "source_file:scan_id").
    """
    mapping = {}
    for hdf_path in hdf_files:
        try:
            with h5py.File(hdf_path, "r") as f:
                if "library" not in f:
                    continue
                lib = f["library"]
                if "precursor_df" not in lib:
                    continue

                prec_df = lib["precursor_df"]
                spec_idx = prec_df["spec_idx"][:]

                if "spectrum_id" in prec_df:
                    for i in range(len(spec_idx)):
                        sid = int(spec_idx[i])
                        raw = prec_df["spectrum_id"][i]
                        mapping[sid] = raw.decode() if isinstance(raw, bytes) else str(raw)
                else:
                    scan_id = prec_df["scan_id"][:]
                    if "source_file" in prec_df:
                        source_files = []
                        for s in prec_df["source_file"][:]:
                            sf = s.decode() if isinstance(s, bytes) else str(s)
                            source_files.append(sf)
                    else:
                        source_files = [hdf_path.stem] * len(spec_idx)

                    for i in range(len(spec_idx)):
                        sid = int(spec_idx[i])
                        mapping[sid] = f"{source_files[i]}:{int(scan_id[i])}"

        except (OSError, KeyError) as e:
            logger.warning(f"Error reading {hdf_path} for spectrum ID mapping: {e}")

    logger.info(f"Built spectrum ID mapping for {len(mapping)} spectra")
    return mapping


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="config")
def main(config: DictConfig) -> None:
    """
    Main function to run inference.
    """
    logger.info(f"Config: {OmegaConf.to_yaml(config)}")
    _validate_config(config)

    model_controller = ModelController(config)
    if Path(config.inference.peak_path).is_dir():
        hdf_files = sorted(Path(config.inference.peak_path).glob("*.hdf"))
    else:
        hdf_files = [Path(config.inference.peak_path)]

    name = Path(config.inference.peak_path).stem
    results = model_controller.evaluate(hdf_files, name=name)
    teardown_distributed()

    if results is None:
        return

    alphabet = model_controller.model.alphabet

    results.predictions["peptide_prediction_detokenized"] = results.predictions["peptide_prediction"].apply(
        lambda x: alphabet.decode(torch.tensor(x), remove_special_tokens=True)
    )
    results.predictions["peptide_prediction_detokenized_unmodified"] = results.predictions["peptide_prediction"].apply(
        lambda x: alphabet.decode(torch.tensor(x), remove_special_tokens=True, remove_modifications=True)
    )

    # Export speclib first (if enabled) to compute sequence_with_bags
    if config.inference.save_speclib:
        if model_controller.datamodule is None or model_controller.datamodule.test_dataset is None:
            raise RuntimeError("Test dataset is not initialized; cannot export SpecLib.")
        speclib_path = Path(config.inference.output_path) / f"{results.name}.hdf"
        _, enriched = export_predictions_as_speclib(
            results=results,
            alphabet=alphabet,
            dataset=model_controller.datamodule.test_dataset,
            output_path=speclib_path,
        )
        # Add sequence_with_bags to predictions for CSV export
        if enriched is not None and "sequence_with_bags" in enriched.precursor_df.columns:
            bags_map = enriched.precursor_df.set_index("spec_idx")["sequence_with_bags"].to_dict()
            results.predictions["sequence_with_bags"] = results.predictions["spec_idx"].map(bags_map)

    # Export in Winnow-compatible format (if enabled)
    if config.inference.save_winnow:
        logger.info("Exporting predictions in Winnow-compatible format...")
        spectrum_id_mapping = build_spectrum_id_mapping(hdf_files)
        winnow_df = inference_output_to_winnow_df(
            output=results.inference_output,
            alphabet=alphabet,
            spectrum_id_mapping=spectrum_id_mapping,
        )
        winnow_path = Path(config.inference.output_path) / f"{results.name}_winnow.csv"
        winnow_df.to_csv(winnow_path, index=False)
        logger.info(f"Winnow-compatible predictions saved to {winnow_path}")

    results.inference_output = None
    results.save(Path(config.inference.output_path))


if __name__ == "__main__":
    main()
