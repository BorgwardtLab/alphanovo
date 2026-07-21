import logging
from pathlib import Path

import h5py
import hydra
import numpy as np
import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

from alphanovo.errors import IsolationWindowInvalid, IsolationWindowMissing
from alphanovo.utils.data import distribute_function, make_chunks
from alphanovo.utils.isolation_window_validation import validate_hdf_file_isolation_windows
from alphanovo.utils.isolation_windows import validate_isolation_window_metadata
from alphanovo.utils.spectra_processing import filter_and_preprocess_spectral_library


def process_training_file(
    file_path: Path,
    output_dir: Path,
    preprocessing_mode: str = "none",
    activations_to_exclude: list[str] = [],
) -> None:
    """
    Preprocess a training file and save the results.

    Parameters
    ----------
    file_path : Path
        Path to training HDF file
    output_dir : Path
        Path to output directory
    preprocessing_mode : str
        Spectra preprocessing mode
    activations_to_exclude : list[str]
        List of activations to exclude
    """
    precursor_data = {}
    fragment_data = {}
    try:
        validate_hdf_file_isolation_windows(file_path)
        with h5py.File(file_path, "r") as f:
            for col in f["library"]["precursor_df"]:
                if col in ["sequence", "mods", "mod_sites", "activation"]:
                    precursor_data[col] = f["library"]["precursor_df"][col][:]
                    if isinstance(precursor_data[col][0], bytes):
                        precursor_data[col] = np.vectorize(lambda x: x.decode("utf-8"))(precursor_data[col])
                else:
                    precursor_data[col] = f["library"]["precursor_df"][col][:]

            fragment_data = {
                "mz": f["library"]["fragment_df"]["mz"][:],
                "intensity": f["library"]["fragment_df"]["intensity"][:],
            }
    except (IsolationWindowMissing, IsolationWindowInvalid):
        raise
    except Exception:
        logging.exception(f"Error processing {file_path.name}")
        return

    raw_lib = SpecLibFlat()
    raw_lib._precursor_df = pd.DataFrame(precursor_data)
    raw_lib._fragment_df = pd.DataFrame(fragment_data)
    raw_lib._protein_df = pd.DataFrame()

    initial_count = len(raw_lib.precursor_df)

    processed_lib = filter_and_preprocess_spectral_library(raw_lib, preprocessing_mode, activations_to_exclude)

    final_count = len(processed_lib.precursor_df)

    if final_count == 0:
        logging.info(f"No samples left after processing {file_path.name}, skipping file.")
        return

    dropped_count = initial_count - final_count
    drop_percentage = (dropped_count / initial_count) * 100 if initial_count else 0

    logging.info(f"Processing {file_path.name}:")
    logging.info(f"Initial samples: {initial_count:,}")
    logging.info(f"Samples after processing: {final_count:,}")
    logging.info(f"Dropped {dropped_count:,} samples ({drop_percentage:.2f}%)")

    output_path = output_dir / file_path.name
    validate_isolation_window_metadata(processed_lib.precursor_df, where=str(output_path))
    processed_lib.save_hdf(str(output_path))


def process_files_worker(
    files: list[Path],
    output_dir: Path,
    preprocessing_mode: str,
    activations_to_exclude: list[str],
) -> None:
    """
    Worker function to process multiple files in parallel.

    Parameters
    ----------
    files : list[Path]
        List of files to process
    output_dir : Path
        Output directory for processed files
    preprocessing_mode : str
        Spectra preprocessing mode
    activations_to_exclude : list[str]
        List of activations to exclude
    """
    for file_path in files:
        process_training_file(
            file_path,
            output_dir,
            preprocessing_mode,
            activations_to_exclude,
        )


@hydra.main(
    version_base="1.3",
    config_path=str(here() / "config" / "preprocessing"),
    config_name="preprocess_training_data",
)
def main(cfg: DictConfig) -> None:
    """
    Main function to preprocess training data.
    It:
    - Denoise and scale the spectra (optional)
    - Limit number of peaks per spectrum (optional)
    - Filter by activation type (optional).
    """
    logging.basicConfig(level=logging.INFO)
    logging.info(OmegaConf.to_yaml(cfg))

    training_input_dir = cfg.training_input_dir
    training_output_dir = cfg.training_output_dir
    preprocessing_mode = cfg.preprocessing_mode
    activations_to_exclude = cfg.activations_to_exclude
    n_jobs = cfg.get("n_jobs", 1)

    Path(training_output_dir).mkdir(parents=True, exist_ok=True)

    training_files = list(Path(training_input_dir).glob("*.hdf"))
    logging.info(f"Found {len(training_files):,} training files")

    chunks = make_chunks(training_files, n=n_jobs)
    distribute_function(
        func=process_files_worker,
        X=chunks,
        n_jobs=n_jobs,
        description="Processing training files",
        total=len(chunks),
        output_dir=Path(training_output_dir),
        preprocessing_mode=preprocessing_mode,
        activations_to_exclude=activations_to_exclude,
    )

    logging.info(f"Training data preprocessing complete. Results saved to {training_output_dir}")


if __name__ == "__main__":
    main()
