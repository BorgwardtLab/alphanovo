"""Sequence native spectra and optional MGF uploads with the same settings as discover."""

import os
from functools import cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from hydra import compose, initialize_config_dir
from pyteomics.auxiliary import PyteomicsError

from alphanovo.cli.inference import CONFIG_DIR, _annotate_block
from alphanovo.runtime import ModelController
from alphanovo.utils.prediction_speclib_writer import decode_prediction_table
from alphanovo.utils.spectrum_inputs import resolve_spectrum_inputs

MAX_SPECTRA = 16
MODEL = "cf86cb605d4497d0f0ad978373215d25d3b3b799"


class InvalidMGFError(ValueError):
    """The submitted file cannot be sequenced as a small MGF."""


def parse_mgf(payload: bytes, folder: Path) -> Path:
    """Convert the upload with AlphaNovo's spectra-only reader and validate the resulting precursors."""
    markers = [line.strip() for line in payload.splitlines() if line.strip() in (b"BEGIN IONS", b"END IONS")]
    if not markers or markers != [b"BEGIN IONS", b"END IONS"] * (len(markers) // 2):
        raise InvalidMGFError("Each spectrum needs a BEGIN IONS line and a matching END IONS line.")
    if len(markers) > 2 * MAX_SPECTRA:
        raise InvalidMGFError(f"Use up to {MAX_SPECTRA} spectra here. Use the CLI for whole runs.")
    source = folder / "input.mgf"
    source.write_bytes(payload)
    try:
        paths, _, _ = resolve_spectrum_inputs(source, folder / "spectra")
    except (ValueError, KeyError, TypeError, IndexError, PyteomicsError, OverflowError) as error:
        raise InvalidMGFError(
            "Check PEPMASS, CHARGE and the fragment m/z and intensity pairs in each spectrum."
        ) from error
    with h5py.File(paths[0], "r+") as lib:
        precursors = lib["library/precursor_df"]
        ids = precursors["spec_idx"][:]
        if len(ids) != len(markers) // 2 or len(set(ids)) != len(ids):
            raise InvalidMGFError("Use a unique SCANS number for each spectrum, or omit SCANS throughout.")
        charges = precursors["charge"][:]
        if not ((charges >= 1) & (charges <= 10)).all():
            raise InvalidMGFError("Provide a precursor charge of 1+ to 10+ for every spectrum, e.g. CHARGE=2+.")
        mz = precursors["precursor_mz_observed"][:]
        if not (np.isfinite(mz) & (mz > 0)).all():
            raise InvalidMGFError("Set PEPMASS to the observed positive precursor m/z for each spectrum.")
        peaks = lib["library/fragment_df"]
        x, y = peaks["mz"][:], peaks["intensity"][:]
        if not (np.isfinite(x) & (x > 0) & np.isfinite(y) & (y >= 0)).all():
            raise InvalidMGFError("Use positive fragment m/z values and nonnegative intensities.")
        for start, stop in zip(precursors["flat_frag_start_idx"][:], precursors["flat_frag_stop_idx"][:], strict=True):
            if not (y[start:stop] > 0).any():
                raise InvalidMGFError("Each spectrum needs peaks with positive intensity.")
        # MGFParser stores seconds. The DDA figure script reads retention times in minutes.
        precursors["rt"][:] /= 60
    return paths[0]


@cache
def controller(mode: str) -> ModelController:
    """Keep the prepared controller for each precursor matching mode."""
    checkpoint = os.environ.get("ALPHANOVO_CHECKPOINT") or hf_hub_download(
        "MannLabs/alphanovo", "alphanovo.ckpt", revision=MODEL, token=False
    )
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(
            config_name="inference",
            overrides=[
                "compute.accelerator=cpu",
                "compute.devices=1",
                "compute.n_workers=0",
                f"inference.precursor_match_mode={mode}",
            ],
        )
    cfg.inference.model.checkpoint = str(Path(checkpoint).resolve())
    model = ModelController(cfg)
    model.prepare_inference()
    return model


def predict(source: bytes | Path, folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return all native CSV rows and the exact top peptidoforms for the figure script."""
    if isinstance(source, Path):
        spectrum = source
        runner = controller("window")
    else:
        spectrum = parse_mgf(source, folder)
        runner = controller("ppm")
    try:
        outputs, _ = runner.predict_prepared([spectrum])
        if not outputs:
            raise InvalidMGFError(
                "No spectra passed preprocessing. Check the precursor mass, charge and fragment peaks."
            )
        alphabet = runner.model.alphabet
        library = runner.datamodule.test_dataset.speclib_flat
        predictions = pd.concat(
            [
                _annotate_block(block, runner.config, alphabet, library)[0]
                for block in runner.prediction_blocks(outputs)
            ],
            ignore_index=True,
        )
        top = predictions.loc[predictions.beam_rank == 0]
        plots = decode_prediction_table(top, alphabet)[["sequence", "mods", "mod_sites"]]
        plots["spec_idx"] = top.spec_idx.astype(int)
        plots["charge"] = top.prec_charge.astype(int)
        plots["spectrum_file"] = str(spectrum)
        plots["source_file"] = top.source_file
        return predictions, plots
    finally:
        runner.release_inference_data()
