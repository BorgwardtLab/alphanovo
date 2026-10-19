import h5py
import numpy as np
import pyarrow as pa
import pyarrow.ipc
import pytest

from scripts.preprocessing.extract_training_sequences import extract_training_sequences


@pytest.fixture(params=["arrow", "hdf"])
def training_dir(tmp_path, request):
    directory = tmp_path / "training"
    directory.mkdir()
    shards = [["PEPTIDEK", "AAAAK", "PEPTIDEK"], ["CCCCR", "AAAAK"]]
    for index, sequences in enumerate(shards):
        if request.param == "hdf":
            with h5py.File(directory / f"{index}.hdf", "w") as handle:
                handle.create_dataset("library/precursor_df/sequence", data=np.array(sequences, dtype="S"))
        else:
            table = pa.table({"sequence": sequences, "mzs": [[1.0, 2.0]] * len(sequences)})
            with (
                pa.OSFile(str(directory / f"{index}.arrow"), "wb") as sink,
                pa.ipc.new_stream(sink, table.schema) as writer,
            ):
                writer.write_table(table)
    return directory


@pytest.mark.parametrize("write_output", [False, True])
def test_extracts_unique_peptides_across_shards(training_dir, tmp_path, write_output):
    output = tmp_path / "nested" / "sequences.txt" if write_output else None

    sequences = extract_training_sequences(str(training_dir), output)

    assert sequences == {"PEPTIDEK", "AAAAK", "CCCCR"}
    if output is not None:
        assert output.read_text().splitlines() == sorted(sequences)


def test_directory_with_no_training_files_fails_loudly(tmp_path):
    (tmp_path / "irrelevant.txt").write_text("not training data")

    with pytest.raises(FileNotFoundError, match="no \\*.hdf or \\*.arrow"):
        extract_training_sequences(str(tmp_path))
