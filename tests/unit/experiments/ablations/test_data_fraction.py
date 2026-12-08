"""Data-scaling subsets link whole source shards and record their row counts."""

import pyarrow as pa
import pytest

from alphanovo.dataset.arrow_dataset import read_hf_split_num_examples
from alphanovo.utils.arrow_splits import write_arrow_stream
from experiments.ablations.training.data_fraction import link_shard_subset


@pytest.fixture
def source_split(tmp_path):
    split = tmp_path / "source" / "train"
    split.mkdir(parents=True)
    for index in range(4):
        table = pa.table({"spec_idx": list(range(10 * index, 10 * index + index + 1))})
        write_arrow_stream(split / f"data-{index:05d}-of-00004.arrow", table)
    return split


def test_subset_records_rows_of_selected_shards(source_split, tmp_path):
    output = tmp_path / "subset"
    manifest = link_shard_subset(source_split, output, shard_count=2, seed=3407)

    expected_rows = sum(int(path.split("-")[-3]) + 1 for path in manifest["files"])
    assert read_hf_split_num_examples(output / "train") == manifest["rows"] == expected_rows
    assert sorted(path.resolve() for path in (output / "train").iterdir()) == sorted(
        source_split / path.split("/")[-1] for path in manifest["files"]
    )
    assert link_shard_subset(source_split, tmp_path / "again", 2, 3407)["files"] == manifest["files"]


def test_subset_rejects_more_shards_than_available(source_split, tmp_path):
    with pytest.raises(ValueError, match="holds 4"):
        link_shard_subset(source_split, tmp_path / "subset", shard_count=5, seed=0)
