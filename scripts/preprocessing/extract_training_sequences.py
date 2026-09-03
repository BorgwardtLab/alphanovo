import logging
from pathlib import Path

import h5py
import hydra
import numpy as np
import pyarrow as pa
import pyarrow.ipc
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here
from tqdm.rich import tqdm

SEQUENCE_COLUMN = "sequence"


def _sequences_from_hdf(file_path: Path) -> set[str]:
    """Unique peptide sequences from one HDF spectral library."""
    with h5py.File(file_path, "r") as f:
        sequences = np.vectorize(lambda x: x.decode("utf-8"))(f["library"]["precursor_df"][SEQUENCE_COLUMN][:])
    return set(sequences)


def _sequences_from_arrow(file_path: Path) -> set[str]:
    """Unique peptide sequences from one Arrow IPC shard.

    Only the ``sequence`` column is materialised. These shards also carry ``mzs``
    and ``intensities``, which dwarf everything else (v0.8's train split is ~73 GB
    across 2048 shards), so reading whole batches would be thousands of times more
    IO than this needs.
    """
    sequences: set[str] = set()
    with pa.memory_map(str(file_path), "rb") as source:
        try:
            reader = pa.ipc.open_stream(source)
            batches = iter(reader)
        except pa.ArrowInvalid:
            source.seek(0)
            file_reader = pa.ipc.open_file(source)
            batches = (file_reader.get_batch(i) for i in range(file_reader.num_record_batches))
        for batch in batches:
            sequences.update(batch.column(SEQUENCE_COLUMN).to_pylist())
    return sequences


def extract_training_sequences(training_dir: str, output: Path | None = None) -> set:
    """
    Extract unique peptide sequences from training data, with an optional text output.

    Handles both HDF spectral libraries and Arrow IPC shards, because the
    training splits changed format between versions: v0.7 is HDF, v0.8 is a
    HuggingFace/Arrow dataset. The format is chosen by what the directory
    actually contains rather than by a flag, so pointing this at either version
    just works.

    Parameters
    ----------
    training_dir : str
        Directory containing training data (``*.hdf`` or ``*.arrow``, searched
        recursively).
    output : Path | None
        Optional newline-separated output path

    Returns
    -------
    set
        Set of unique peptide sequences

    Raises
    ------
    FileNotFoundError
        If the directory holds neither HDF nor Arrow files. Silently returning an
        empty set here would produce a de-leaking filter that removes nothing.
    """
    root = Path(training_dir)
    hdf_files = sorted(root.rglob("*.hdf"))
    arrow_files = [] if hdf_files else sorted(root.rglob("*.arrow"))

    if hdf_files:
        training_files, reader = hdf_files, _sequences_from_hdf
    elif arrow_files:
        training_files, reader = arrow_files, _sequences_from_arrow
    else:
        raise FileNotFoundError(f"no *.hdf or *.arrow training files under {root}")

    logging.info(f"Reading {len(training_files)} {'HDF' if hdf_files else 'Arrow'} file(s) from {root}")
    unique_sequences: set[str] = set()
    for file_path in tqdm(training_files, desc="Processing training files"):
        unique_sequences.update(reader(file_path))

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
