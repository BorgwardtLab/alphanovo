"""Observed-only selection preserves spectra and excludes offline expansion."""

import json

import pyarrow as pa
import pytest
from pyarrow import ipc

from alphanovo.utils.arrow_splits import write_arrow_stream
from experiments.ablations.training.observed_only import ORIGINAL_PROVENANCE, observed_rows, prepare_observed_only


@pytest.fixture
def expanded_rows():
    return pa.Table.from_pylist(
        [
            {
                "spec_idx": index,
                "sequence": "PEPTIDE",
                "mzs": [100.0 + index, 200.0],
                "intensities": [0.5, 1.0],
                "fragment_types": [1, 2],
                "observed_noise_match_level": level,
                **ORIGINAL_PROVENANCE,
            }
            for index, level in enumerate(["original", "context", "original_no_donor", "original", "original"])
        ]
    )


def test_balanced_observed_split_preserves_all_fields(tmp_path, expanded_rows):
    source = tmp_path / "source"
    source.mkdir()
    write_arrow_stream(source / "data-00000-of-00002.arrow", expanded_rows.slice(0, 2))
    write_arrow_stream(source / "data-00001-of-00002.arrow", expanded_rows.slice(2))
    destination = tmp_path / "observed"
    manifest = prepare_observed_only(source, destination, num_shards=2)
    outputs = []
    for path in sorted((destination / "train").glob("*.arrow")):
        with path.open("rb") as handle:
            outputs.append(ipc.open_stream(handle).read_all())
    assert [table.num_rows for table in outputs] == [2, 1]
    assert pa.concat_tables(outputs).equals(expanded_rows.take([0, 3, 4]))
    assert manifest["source_rows"] == 5
    assert manifest["retained_rows"] == 3
    assert json.loads((destination / "dataset_dict.json").read_text())["splits"]["train"]["num_examples"] == 3
    with pytest.raises(FileExistsError):
        prepare_observed_only(source, destination, num_shards=2)


@pytest.mark.parametrize("column", ORIGINAL_PROVENANCE)
def test_inconsistent_original_provenance_is_rejected(expanded_rows, column):
    expected = ORIGINAL_PROVENANCE[column]
    values = expanded_rows[column].to_pylist()
    values[0] = "synthetic" if isinstance(expected, str) else expected + 1
    table = expanded_rows.set_column(expanded_rows.schema.get_field_index(column), column, pa.array(values))
    with pytest.raises(ValueError, match=column):
        observed_rows(table)
