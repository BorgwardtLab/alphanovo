import logging
import h5py
import numpy as np
from pathlib import Path
from tqdm.rich import tqdm
import hydra
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here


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


@hydra.main(
    version_base="1.3",
    config_path=str(here() / "config" / "preprocessing"),
    config_name="extract_training_sequences",
)
def main(cfg: DictConfig) -> None:
    """
    Main function to extract unique peptide sequences from training data.
    """
    logging.basicConfig(level=logging.INFO)
    logging.info(OmegaConf.to_yaml(cfg))

    training_dir = cfg.training_dir
    cache_file = cfg.cache_file

    cache_path = Path(cache_file) if cache_file else None
    training_sequences = extract_training_sequences(training_dir, cache_path)
    logging.info(f"Found {len(training_sequences):,} unique sequences in training data")


if __name__ == "__main__":
    main()
