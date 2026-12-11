# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "peptdeep==1.5.1",
#   "alphabase==1.10.0",
#   "numpy==1.26.4",
#   "pandas==2.3.3",
#   "pyarrow==25.0.1",
#   "torch==2.6.0",
#   "transformers==4.57.6",
#   "h5py==3.16.0",
#   "pyyaml",
#   "typer==0.27.2",
#   "loguru==0.7.3",
# ]
# ///
"""Predict the b and y fragment intensities of every first candidate with the public AlphaPeptDeep MS2 model.

Writes ``predicted_fragments_<instrument>.parquet`` next to the residue table of one spectra name: one row per
cleavage site of each first candidate with the predicted intensity of its b and y ions at fragment charges 1 and 2.
AlphaPeptDeep scales each precursor's prediction to a most intense fragment of 1. The collision energy is the one
stored with each spectrum; the instrument is a model setting of AlphaPeptDeep, not read from the data.

Runs in its own environment because AlphaPeptDeep pins other versions than AlphaNovo::

    uv run --script experiments/aa_score_fragment_evidence/predicted_fragments.py Chromera_Velia --instrument Lumos
"""

import sys
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import pandas as pd
import torch
import typer
import yaml
from loguru import logger
from peptdeep.pretrained_models import ModelManager

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")
CANDIDATE_IDENTITY = ["source_file", "spec_idx", "beam_rank"]
FRAGMENT_TYPES = ["b_z1", "b_z2", "y_z1", "y_z2"]


def stored_collision_energy(directory: Path) -> pd.DataFrame:
    """``source_file``, ``spec_idx`` and ``nce`` of every spectrum in the HDF chunks of ``directory``."""
    frames = []
    for path in sorted(directory.glob("*.hdf")):
        with h5py.File(path, "r") as file:
            group = file["library"]["precursor_df"]
            frames.append(
                pd.DataFrame(
                    {
                        "source_file": [name.decode() for name in group["source_file"][:]],
                        "spec_idx": group["spec_idx"][:],
                        "nce": group["nce"][:].astype(np.float64),
                    }
                )
            )
    if not frames:
        raise FileNotFoundError(f"No HDF spectra in {directory}.")
    return pd.concat(frames, ignore_index=True)


def site_table(prediction: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per cleavage site: row k of a precursor's fragment block is the cleavage after residue k + 1."""
    precursors = prediction["precursor_df"]
    intensity = prediction["fragment_intensity_df"]
    starts = precursors["frag_start_idx"].to_numpy()
    counts = precursors["frag_stop_idx"].to_numpy() - starts
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    rows = np.repeat(starts, counts) + offsets
    table = precursors[CANDIDATE_IDENTITY].iloc[np.repeat(np.arange(len(precursors)), counts)].reset_index(drop=True)
    table["site"] = offsets + 1
    block = intensity.iloc[rows].reset_index(drop=True)
    table["predicted_b"] = (block["b_z1"] + block["b_z2"]).to_numpy(dtype=np.float32)
    table["predicted_y"] = (block["y_z1"] + block["y_z2"]).to_numpy(dtype=np.float32)
    return table


app = typer.Typer(add_completion=False)


@app.command()
def main(
    name: Annotated[str, typer.Argument(help="Spectra name from the configuration.")],
    instrument: Annotated[str, typer.Option(help="AlphaPeptDeep instrument setting, such as Lumos or QE.")],
    config_path: Annotated[Path, typer.Option("--config", help="Experiment configuration.")] = DEFAULT_CONFIG,
    threads: Annotated[int, typer.Option(help="Torch CPU threads.")] = 8,
) -> None:
    """Predict b and y intensities per cleavage site for the first candidates of one spectra name."""
    config = yaml.safe_load(config_path.read_text())
    output_dir = REPOSITORY / config["output_dir"] / name
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / f"predicted_fragments_{instrument}.log")
    torch.set_num_threads(threads)

    candidates = pd.read_parquet(
        output_dir / "candidates.parquet",
        columns=[*CANDIDATE_IDENTITY, "sequence", "mods", "mod_sites", "charge"],
        filters=[("beam_rank", "==", 0)],
    )
    energies = stored_collision_energy(Path(config["spectra"][name]["path"]))
    precursors = candidates.merge(energies, on=["source_file", "spec_idx"], how="left", validate="one_to_one")
    if precursors["nce"].isna().any():
        raise ValueError(f"{int(precursors['nce'].isna().sum())} candidates have no stored collision energy.")
    precursors = precursors.assign(nAA=precursors["sequence"].str.len(), instrument=instrument)
    logger.info(
        "{:,} first candidates, collision energies {}, instrument {}.",
        len(precursors),
        sorted(precursors["nce"].unique()),
        instrument,
    )

    model = ModelManager(device="gpu" if torch.cuda.is_available() else "cpu")
    model.instrument = instrument
    prediction = model.predict_all(precursors, predict_items=["ms2"], frag_types=FRAGMENT_TYPES, multiprocessing=False)
    predicted = prediction["precursor_df"]
    missing = len(precursors) - len(predicted)
    if missing:
        logger.warning("AlphaPeptDeep returned no prediction for {:,} candidates.", missing)
    sites = site_table(prediction)
    expected_sites = int((predicted["nAA"] - 1).sum())
    if len(sites) != expected_sites:
        raise ValueError(f"Expected {expected_sites:,} cleavage sites, got {len(sites):,}.")
    path = output_dir / f"predicted_fragments_{instrument}.parquet"
    sites.to_parquet(path, index=False)
    logger.info("Wrote {} ({:,} sites of {:,} candidates).", path, len(sites), len(predicted))


if __name__ == "__main__":
    app()
