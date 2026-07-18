import logging
from pathlib import Path

import h5py
import hydra
import numpy as np
import pandas as pd
from alphabase.peptide.fragment import remove_unused_fragments
from alphabase.spectral_library.flat import SpecLibFlat
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here
from tqdm.rich import tqdm

from alphanovo.utils.isolation_window_validation import validate_hdf_file_isolation_windows
from alphanovo.utils.isolation_windows import validate_isolation_window_metadata
from alphanovo.utils.spectra_processing import filter_and_preprocess_spectral_library


def filter_file(
    file_path: Path,
    training_sequences: set,
    output_dir: Path,
    preprocessing_mode: str = "none",
    activations_to_exclude: list[str] = [],
) -> None:
    """
    Filter a validation file by removing sequences already present in the training data.

    Parameters
    ----------
    file_path    : Path
        Path to validation HDF file
    training_sequences : set
        Set of unique sequences in training data
    output_dir : Path
        Path to output directory
    preprocessing_mode : str
        Spectra preprocessing mode:
        - "none": No preprocessing
        - "filter_only": Preprocess to identify and filter out bad spectra but
            keep original data
        - "replace": Preprocess and replace with preprocessed versions
    activations_to_exclude : list[str]
        List of activations to exclude
    """
    validate_hdf_file_isolation_windows(file_path)

    with h5py.File(file_path, "r") as f:
        precursor_data = {}

        for col in f["library"]["precursor_df"]:
            if col in ["sequence", "mods", "mod_sites", "activation"]:
                precursor_data[col] = np.vectorize(lambda x: x.decode("utf-8"))(f["library"]["precursor_df"][col][:])
            else:
                precursor_data[col] = f["library"]["precursor_df"][col][:]

        fragment_data = {
            "mz": f["library"]["fragment_df"]["mz"][:],
            "intensity": f["library"]["fragment_df"]["intensity"][:],
        }

    precursor_df = pd.DataFrame(precursor_data)
    fragment_df = pd.DataFrame(fragment_data)
    initial_count = len(precursor_df)

    mask = ~precursor_df["sequence"].isin(training_sequences)
    precursor_df = precursor_df[mask]

    if precursor_df.empty:
        logging.info(f"No samples left after filtering {file_path.name}, skipping file.")
        return

    filtered_lib = SpecLibFlat()
    filtered_lib._precursor_df = precursor_df
    filtered_lib._fragment_df = fragment_df
    filtered_lib._protein_df = pd.DataFrame()

    # Remove unused fragments
    filtered_lib._precursor_df, filtered_fragment_df = remove_unused_fragments(
        filtered_lib.precursor_df,
        (filtered_lib._fragment_df,),
        frag_start_col="flat_frag_start_idx",
        frag_stop_col="flat_frag_stop_idx",
    )
    filtered_lib._fragment_df = filtered_fragment_df[0]

    # Process the filtered library
    processed_lib = filter_and_preprocess_spectral_library(filtered_lib, preprocessing_mode, activations_to_exclude)

    final_count = len(processed_lib.precursor_df)

    if final_count == 0:
        logging.info(f"No samples left after processing {file_path.name}, skipping file.")
        return

    dropped_count = initial_count - final_count
    drop_percentage = (dropped_count / initial_count) * 100 if initial_count else 0

    logging.info(f"Processing {file_path.name}:")
    logging.info(f"Initial samples: {initial_count:,}")
    logging.info(f"Samples after filtering and processing: {final_count:,}")
    logging.info(f"Dropped {dropped_count:,} samples ({drop_percentage:.2f}%)")

    output_path = output_dir / file_path.name
    validate_isolation_window_metadata(processed_lib.precursor_df, where=str(output_path))
    processed_lib.save_hdf(str(output_path))


@hydra.main(
    version_base="1.3",
    config_path=str(here() / "config" / "preprocessing"),
    config_name="filter_validation_data",
)
def main(cfg: DictConfig) -> None:
    """
    Main function to filter and process validation data.
    It:
    - Filters out sequences that appear in training data
    - Denoise and scale the spectra (optional)
    - Limit number of peaks per spectrum (optional)
    - Filter by activation type (optional).
    """
    logging.basicConfig(level=logging.INFO)
    logging.info(OmegaConf.to_yaml(cfg))

    validation_dir = cfg.validation_dir
    output_dir = cfg.output_dir
    sequences_file = cfg.sequences_file
    preprocessing_mode = cfg.preprocessing_mode
    activations_to_exclude = cfg.activations_to_exclude

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if sequences_file and Path(sequences_file).exists():
        with open(sequences_file) as f:
            training_sequences = set(f.read().splitlines())
        logging.info(f"Loaded {len(training_sequences):,} unique sequences from {sequences_file}")
    else:
        logging.warning("No file with training sequences provided or file does not exist. Using empty set.")
        training_sequences = set()

    validation_files_paths = list(Path(validation_dir).rglob("*.hdf"))
    logging.info(f"Found {len(validation_files_paths):,} validation files")

    if not validation_files_paths:
        logging.warning(f"No validation files found in {validation_dir}")
        return

    for val_file in tqdm(validation_files_paths, desc="Processing validation files"):
        filter_file(
            val_file,
            training_sequences,
            Path(output_dir),
            preprocessing_mode,
            activations_to_exclude,
        )

    logging.info(f"Validation data filtering complete. Results saved to {output_dir}")


if __name__ == "__main__":
    main()
