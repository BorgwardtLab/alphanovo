import logging
from pathlib import Path

import h5py
import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here
from tqdm.rich import tqdm


def extract_training_sequences(training_dir: str, output: Path | None = None) -> set:
    """
    Extract unique peptide sequences from training data, with an optional text output.

    Parameters
    ----------
    training_dir : str
        Directory containing training HDF files
    output : Path | None
        Optional newline-separated output path

    Returns
    -------
    set
        Set of unique peptide sequences
    """
    training_files = list(Path(training_dir).rglob("*.hdf"))
    unique_sequences = set()

    for file_path in tqdm(training_files, desc="Processing training files"):
        with h5py.File(file_path, "r") as f:
            sequences = np.vectorize(lambda x: x.decode("utf-8"))(f["library"]["precursor_df"]["sequence"][:])
            unique_sequences.update(sequences)

    if output:
        logging.info(f"Writing sequences to: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("\n".join(sorted(unique_sequences)) + "\n")

    return unique_sequences


@hydra.main(
    version_base="1.3",
    config_path=str(here() / "config" / "preprocessing"),
    config_name="extract_training_sequences",
)
def main(cfg: DictConfig) -> None:
    """Main function to extract unique peptide sequences from training data."""
    logging.basicConfig(level=logging.INFO)
    logging.info(OmegaConf.to_yaml(cfg))

    training_dir = cfg.training_dir
    output = cfg.output

    output_path = Path(output) if output else None
    training_sequences = extract_training_sequences(training_dir, output_path)
    logging.info(f"Found {len(training_sequences):,} unique sequences in training data")


if __name__ == "__main__":
    main()
