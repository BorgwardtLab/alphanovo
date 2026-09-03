import h5py
import numpy as np
import pyarrow as pa
import pyarrow.ipc
import pytest

from scripts.preprocessing.extract_training_sequences import extract_training_sequences


@pytest.fixture
def arrow_dir(tmp_path):
    """Two Arrow IPC shards carrying a sequence column plus a bulky payload column."""
    directory = tmp_path / "arrow_train"
    directory.mkdir()
    shards = {
        "data-00000-of-00002.arrow": ["PEPTIDEK", "AAAAK", "PEPTIDEK"],
        "data-00001-of-00002.arrow": ["CCCCR", "AAAAK"],
    }
    for name, sequences in shards.items():
        table = pa.table(
            {
                "sequence": pa.array(sequences),
                "mzs": pa.array([[1.0, 2.0]] * len(sequences)),
            }
        )
        with pa.OSFile(str(directory / name), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
    return directory


@pytest.fixture
def hdf_dir(tmp_path):
    """One HDF spectral library in the layout the v0.7 training split uses."""
    directory = tmp_path / "hdf_train"
    directory.mkdir()
    with h5py.File(directory / "lib.hdf", "w") as handle:
        handle.create_dataset(
            "library/precursor_df/sequence",
            data=np.array([b"PEPTIDEK", b"MMMMR", b"PEPTIDEK"]),
        )
    return directory


def test_arrow_shards_are_read_and_deduplicated(arrow_dir):
    """v0.8's training split is Arrow, so the extractor must handle it, not just HDF."""
    sequences = extract_training_sequences(str(arrow_dir))

    assert sequences == {"PEPTIDEK", "AAAAK", "CCCCR"}


def test_hdf_still_works(hdf_dir):
    """v0.7's split is HDF; adding Arrow support must not break the original path."""
    sequences = extract_training_sequences(str(hdf_dir))

    assert sequences == {"PEPTIDEK", "MMMMR"}


def test_cache_file_round_trips(arrow_dir, tmp_path):
    """The cached list is what the de-leaking filter consumes, so it must match exactly."""
    cache = tmp_path / "nested" / "sequences.txt"

    sequences = extract_training_sequences(str(arrow_dir), cache)

    assert set(cache.read_text().splitlines()) == sequences


def test_directory_with_no_training_files_fails_loudly(tmp_path):
    """An empty peptide set would silently produce a filter that de-leaks nothing.

    That is the failure mode that let v0.7's N_crassa ship unfiltered, so this
    must raise rather than return an empty set.
    """
    (tmp_path / "irrelevant.txt").write_text("not training data")

    with pytest.raises(FileNotFoundError, match="no \\*.hdf or \\*.arrow"):
        extract_training_sequences(str(tmp_path))
