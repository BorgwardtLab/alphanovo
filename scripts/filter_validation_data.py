import logging
import shutil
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

from alphapeptseq.dataset.dataset import SpectraDataset
from alphapeptseq.utils.data import distribute_function, make_chunks


def extract_training_sequences(
    training_dir: str, cache_file: Path | None = None
) -> set:
    """
    Extract unique peptide sequences from training data, with optional caching.

    Parameters
    ----------
    training_dir : str
        Directory containing training HDF files
    cache_file : Path | None
        Path to cache file for saving/loading sequences

    Returns
    -------
    set
        Set of unique peptide sequences
    """
    if cache_file and cache_file.exists():
        logging.info(f"Loading sequences from cache: {cache_file}")
        with open(cache_file, "r") as f:
            return set(f.read().splitlines())

    training_files = list(Path(training_dir).rglob("*.hdf"))
    unique_sequences = set()

    for file_path in tqdm(training_files, desc="Processing training files"):
        with h5py.File(file_path, "r") as f:
            sequences = np.vectorize(lambda x: x.decode("utf-8"))(
                f["library"]["precursor_df"]["sequence"][:]
            )
            unique_sequences.update(sequences)

    if cache_file:
        logging.info(f"Saving sequences to cache: {cache_file}")
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w") as f:
            f.write("\n".join(unique_sequences))

    return unique_sequences


def preprocess_spectra(
    spectra: SpecLibFlat,
) -> tuple[list[np.ndarray], list[np.ndarray], list[bool]]:
    """
    Preprocess the spectra by removing noise peaks and scaling the peak intensities.
    """
    preprocessed_mzs = []
    preprocessed_intensities = []
    preprocessed_success_mask = []
    for n, (start, stop, precursor_mz, precursor_charge) in enumerate(
        zip(
            spectra.precursor_df["flat_frag_start_idx"],
            spectra.precursor_df["flat_frag_stop_idx"],
            spectra.precursor_df["precursor_mz"],
            spectra.precursor_df["charge"],
        )
    ):
        mzs, intensities = SpectraDataset._get_spectrum_data(
            spectra.fragment_df, start, stop
        )
        try:
            mzs, intensities = SpectraDataset._preprocess_spectrum(
                mzs, intensities, precursor_mz, precursor_charge, n_peaks=2000
            )
        except ValueError as e:
            logging.warning(f"Error preprocessing spectrum {n}: {e}")
            preprocessed_success_mask.append(False)
            continue
        preprocessed_mzs.append(mzs)
        preprocessed_intensities.append(intensities)
        preprocessed_success_mask.append(True)
    return preprocessed_mzs, preprocessed_intensities, preprocessed_success_mask


def filter_file(
    file_path: Path,
    training_sequences: set,
    output_dir: Path,
    preprocess_spectra_spectrum_utils: bool = False,
    skip_bad_spectra_only: bool = False,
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
    preprocess_spectra_spectrum_utils : bool
        Whether to preprocess spectra using spectrum_utils
    skip_bad_spectra_only : bool
        When true, will attempt to preprocess spectra but only filter out bad ones
        without replacing the original spectral data with preprocessed versions
    activations_to_exclude : list[str]
        List of activations to exclude
    """
    with h5py.File(file_path, "r") as f:
        precursor_data = {}

        for col in f["library"]["precursor_df"]:
            if col in ["sequence", "mods", "mod_sites", "activation"]:
                precursor_data[col] = np.vectorize(lambda x: x.decode("utf-8"))(
                    f["library"]["precursor_df"][col][:]
                )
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
    filtered_precursor_df = precursor_df[mask].copy()

    filtered_precursor_df, filtered_fragment_df = remove_unused_fragments(
        filtered_precursor_df,
        [fragment_df],
        frag_start_col="flat_frag_start_idx",
        frag_stop_col="flat_frag_stop_idx",
    )

    filtered_lib = SpecLibFlat()
    filtered_lib.precursor_df = filtered_precursor_df
    filtered_lib._fragment_df = filtered_fragment_df[0]
    filtered_lib._protein_df = pd.DataFrame()

    if activations_to_exclude:
        activation_mask = ~filtered_lib.precursor_df["activation"].str.contains(
            "|".join(activations_to_exclude), case=False, na=False
        )
        filtered_lib.precursor_df = filtered_lib.precursor_df[activation_mask]

    if filtered_lib.precursor_df.empty:
        logging.info(
            f"No samples left after filtering {file_path.name}, skipping file."
        )
        return

    if preprocess_spectra_spectrum_utils:
        (
            preprocessed_mzs,
            preprocessed_intensities,
            preprocessed_success_mask,
        ) = preprocess_spectra(filtered_lib)
        filtered_lib.precursor_df = filtered_lib.precursor_df[
            preprocessed_success_mask
        ]

        if skip_bad_spectra_only:
            filtered_lib.precursor_df, filtered_fragment_dfs = (
                remove_unused_fragments(
                    filtered_lib.precursor_df,
                    [filtered_lib._fragment_df],
                    frag_start_col="flat_frag_start_idx",
                    frag_stop_col="flat_frag_stop_idx",
                )
            )
            filtered_lib._fragment_df = filtered_fragment_dfs[0]

        else:
            filtered_lib._fragment_df = pd.DataFrame()
            filtered_lib._fragment_df["mz"] = np.concatenate(preprocessed_mzs)
            filtered_lib._fragment_df["intensity"] = np.concatenate(
                preprocessed_intensities
            )
            indices = np.cumsum([0] + [len(mzs) for mzs in preprocessed_mzs])
            filtered_lib.precursor_df["flat_frag_start_idx"] = indices[:-1]
            filtered_lib.precursor_df["flat_frag_stop_idx"] = indices[1:]

    final_count = len(filtered_lib.precursor_df)

    dropped_count = initial_count - final_count
    drop_percentage = (
        (dropped_count / initial_count) * 100 if initial_count else 0
    )

    logging.info(f"Processing {file_path.name}:")
    logging.info(f"Initial samples: {initial_count:,}")
    logging.info(f"Samples after filtering: {final_count:,}")
    logging.info(f"Dropped {dropped_count:,} samples ({drop_percentage:.2f}%)")

    if final_count == 0:
        logging.info(
            f"No samples left after filtering {file_path.name}, skipping file."
        )
        return

    output_path = output_dir / file_path.name
    filtered_lib.save_hdf(str(output_path))


def copy_validation_files(
    source_dir: str, validation_dir: str, validation_files: list
) -> None:
    """
    Copy specified validation files from source directory to validation directory.

    Parameters
    ----------
    source_dir : str
        Source directory containing validation files
    validation_dir : str
        Destination directory for validation files
    validation_files : list
        List of validation file names to copy

    Notes
    -----
    Creates the validation directory if it doesn't exist. Logs warnings for any
    validation files that are not found in the source directory.
    """
    source_path = Path(source_dir)
    validation_path = Path(validation_dir)
    validation_path.mkdir(parents=True, exist_ok=True)

    logging.info(f"Copying validation files to {validation_dir}.")

    for val_file in validation_files:
        source_file = source_path / val_file
        if source_file.exists():
            shutil.copy2(source_file, validation_path / val_file)
            logging.info(f"Copied validation file: {val_file}")
        else:
            logging.warning(f"Validation file not found: {val_file}")

    logging.info(f"Validation files copied to {validation_dir}.")


def process_files_worker(
    files: list[Path],
    training_sequences: set,
    output_dir: Path,
    preprocess_spectra_spectrum_utils: bool,
    skip_bad_spectra_only: bool,
    activations_to_exclude: list[str],
) -> None:
    """
    Worker function to process multiple files in parallel.

    Parameters
    ----------
    files : list[Path]
        List of files to process
    training_sequences : set
        Set of unique sequences in training data
    output_dir : Path
        Output directory for processed files
    preprocess_spectra_spectrum_utils : bool
        Whether to preprocess spectra
    skip_bad_spectra_only : bool
        When true, will attempt to preprocess spectra but only filter out bad ones
        without replacing the original spectral data with preprocessed versions
    activations_to_exclude : list[str]
        List of activations to exclude
    """
    for file_path in files:
        filter_file(
            file_path,
            training_sequences,
            output_dir,
            preprocess_spectra_spectrum_utils,
            skip_bad_spectra_only,
            activations_to_exclude,
        )


@hydra.main(
    version_base="1.3",
    config_path=str(here() / "config"),
    config_name="filter_validation_data",
)
def main(cfg: DictConfig) -> None:
    """
    Main function to process training and validation data.
    It:
    - Indexes the sequence (optional) in case we want to remove sequence leakage
    - Denoise and scale the spectra (optional)
    - Limit number of peaks per spectrum (optional)
    """
    logging.basicConfig(level=logging.INFO)
    logging.info(OmegaConf.to_yaml(cfg))

    # Extract parameters from configuration
    source_dir = cfg.source_dir
    training_dir = cfg.training_dir
    validation_dir = cfg.validation_dir
    output_dir = cfg.output_dir
    cache_file = cfg.cache_file
    validation_files = cfg.validation_files
    preprocess_spectra_spectrum_utils = cfg.preprocess_spectra_spectrum_utils
    skip_bad_spectra_only = cfg.skip_bad_spectra_only
    activations_to_exclude = cfg.activations_to_exclude
    n_jobs = cfg.get("n_jobs", 1)

    # Ensure output directories exist
    Path(training_dir).mkdir(parents=True, exist_ok=True)
    Path(validation_dir).mkdir(parents=True, exist_ok=True)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Copy data to training directory, excluding validation files
    training_file_paths = list(Path(source_dir).rglob("*.hdf"))
    training_files = [
        f
        for f in training_file_paths
        if not (validation_files and f.name in validation_files)
    ]

    # Process training files in parallel
    chunks = make_chunks(training_files, n=n_jobs)
    distribute_function(
        func=process_files_worker,
        X=chunks,
        n_jobs=n_jobs,
        description="Processing training files",
        total=len(chunks),
        training_sequences=set(),
        output_dir=Path(training_dir),
        preprocess_spectra_spectrum_utils=preprocess_spectra_spectrum_utils,
        skip_bad_spectra_only=skip_bad_spectra_only,
        activations_to_exclude=activations_to_exclude,
    )

    # Copy validation files to validation directory
    if not validation_files:
        validation_files = []
    copy_validation_files(source_dir, validation_dir, validation_files)

    # Extract unique sequences from training data
    cache_path = Path(cache_file) if cache_file else None
    training_sequences = extract_training_sequences(training_dir, cache_path)
    logging.info(
        f"Found {len(training_sequences):,} unique sequences in training data"
    )

    # Process validation files
    validation_files_paths = list(Path(validation_dir).rglob("*.hdf"))
    for val_file in tqdm(
        validation_files_paths, desc="Processing validation files"
    ):
        filter_file(
            val_file,
            training_sequences,
            Path(output_dir),
            preprocess_spectra_spectrum_utils,
            skip_bad_spectra_only,
            activations_to_exclude,
        )


if __name__ == "__main__":
    main()
