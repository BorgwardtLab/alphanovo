"""Tests for peptide-level filtering of Arrow validation splits."""

import json
from pathlib import Path

import pyarrow as pa
import pytest
from pyarrow import ipc

from alphanovo.dataset.arrow_dataset import read_hf_split_num_examples
from scripts.preprocessing.filter_validation_arrow import filter_validation_arrow, species_of


def _write_train_split(directory: Path, shards: list[list[str]]) -> None:
    directory.mkdir(parents=True)
    for index, sequences in enumerate(shards):
        table = pa.table({"sequence": sequences})
        path = directory / f"data-{index:05d}-of-{len(shards):05d}.arrow"
        with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
            writer.write_table(table)


def _write_validation_split(directory: Path, rows: list[dict[str, object]]) -> None:
    directory.mkdir(parents=True)
    table = pa.Table.from_pylist(rows)
    with (directory / "data-00000-of-00001.arrow").open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _read_split(root: Path, split: str) -> pa.Table:
    path = next((root / split).glob("data-*.arrow"))
    with path.open("rb") as handle:
        return ipc.open_stream(handle).read_all()


@pytest.mark.parametrize(
    ("partition", "expected"),
    [
        ("prefix_Chromera Velia_suffix", "Chromera_Velia"),
        ("prefix_monodelphis_domestica_suffix", "Monodelphis_domestica"),
        ("prefix_N crassa_suffix", "N_crassa"),
        ("prefix_Oryzias_latipes_suffix", "Oryzias_latipes"),
        ("prefix_Phaeodactylum tricornutum_suffix", "Phaeodactylum_tricornutum"),
    ],
)
def test_species_of_normalizes_spaces_underscores_and_case(partition: str, expected: str) -> None:
    assert species_of(partition) == expected


def test_species_of_rejects_unknown_partition() -> None:
    with pytest.raises(ValueError, match="Could not determine species"):
        species_of("unmapped_partition")


def test_filter_unions_training_splits_partitions_species_and_preserves_source_ids(tmp_path: Path) -> None:
    train_a = tmp_path / "train-a"
    train_b = tmp_path / "train-b"
    validation = tmp_path / "validation"
    output = tmp_path / "output"
    extra = tmp_path / "extra.txt"

    _write_train_split(train_a, [["PEPTLDE"], ["UNRELATED"]])
    _write_train_split(train_b, [[" second "]])
    _write_validation_split(
        validation,
        [
            {
                "spec_idx": 10,
                "sequence": "PEPTIDE",
                "mods": "Oxidation@M",
                "metadata_partition_name": "study_Monodelphis_domestica_run",
            },
            {
                "spec_idx": 11,
                "sequence": "SECOND",
                "mods": "",
                "metadata_partition_name": "study_Chromera Velia_run",
            },
            {
                "spec_idx": 12,
                "sequence": "EXTRA",
                "mods": "",
                "metadata_partition_name": "study_N_crassa_run",
            },
            {
                "spec_idx": 10,
                "sequence": "KEEP",
                "mods": "",
                "metadata_partition_name": "study_Phaeodactylum tricornutum_run",
            },
            {
                "spec_idx": 10,
                "sequence": "STAY",
                "mods": "",
                "metadata_partition_name": "study_Oryzias_latipes_run",
            },
        ],
    )
    extra.write_text("extra\nnot-in-validation\n")

    summary = filter_validation_arrow(
        [train_a, train_b],
        validation,
        output,
        workers=2,
        by_species=True,
        extra_sequences=extra,
    )

    metadata = json.loads((output / "dataset_dict.json").read_text())["splits"]
    assert set(metadata) == {
        "Chromera_Velia",
        "Monodelphis_domestica",
        "N_crassa",
        "Oryzias_latipes",
        "Phaeodactylum_tricornutum",
    }
    assert metadata["Monodelphis_domestica"]["num_examples"] == 0
    assert metadata["Chromera_Velia"]["num_examples"] == 0
    assert metadata["N_crassa"]["num_examples"] == 0
    assert read_hf_split_num_examples(output / "Phaeodactylum_tricornutum") == 1

    clean = pa.concat_tables([_read_split(output, "Phaeodactylum_tricornutum"), _read_split(output, "Oryzias_latipes")])
    assert clean.column("sequence").to_pylist() == ["KEEP", "STAY"]
    assert clean.column("source_spec_idx").to_pylist() == [10, 10]
    assert clean.column("spec_idx").to_pylist() == [3, 4]
    assert len(set(clean.column("spec_idx").to_pylist())) == clean.num_rows

    assert summary["leaked_unique_sequences_per_train"] == {str(train_a): 1, str(train_b): 1}
    assert summary["leaked_unique_sequences_union"] == 3
    assert summary["extra_sequences_total"] == 2
    assert summary["extra_sequences_in_validation"] == 1
    assert summary["residual_overlap_unique_sequences"] == 0
    assert summary["validation_rows_after"] == 2


def test_default_output_is_loadable_and_requires_explicit_overwrite(tmp_path: Path) -> None:
    train = tmp_path / "train"
    validation = tmp_path / "validation"
    output = tmp_path / "output"
    _write_train_split(train, [["LEAK"]])
    _write_validation_split(
        validation,
        [
            {"spec_idx": 7, "sequence": "LEAK", "metadata_partition_name": "unused"},
            {"spec_idx": 7, "sequence": "KEEP", "metadata_partition_name": "unused"},
        ],
    )

    filter_validation_arrow([train], validation, output, workers=1)

    assert read_hf_split_num_examples(output / "validation") == 1
    clean = _read_split(output, "validation")
    assert clean.column("sequence").to_pylist() == ["KEEP"]
    assert clean.column("spec_idx").to_pylist() == [1]
    assert clean.column("source_spec_idx").to_pylist() == [7]

    with pytest.raises(FileExistsError, match="--overwrite"):
        filter_validation_arrow([train], validation, output, workers=1)

    filter_validation_arrow([train], validation, output, workers=1, overwrite=True)
    assert read_hf_split_num_examples(output / "validation") == 1


def test_mass_equivalent_sequences_are_not_validation_identity_matches(tmp_path: Path) -> None:
    train = tmp_path / "train"
    validation = tmp_path / "validation"
    output = tmp_path / "output"
    _write_train_split(train, [["GG", "AG"]])
    _write_validation_split(
        validation,
        [
            {"spec_idx": 1, "sequence": "N", "metadata_partition_name": "unused"},
            {"spec_idx": 2, "sequence": "Q", "metadata_partition_name": "unused"},
        ],
    )

    summary = filter_validation_arrow([train], validation, output, workers=1)

    clean = _read_split(output, "validation")
    assert clean.column("sequence").to_pylist() == ["N", "Q"]
    assert summary["residual_overlap_unique_sequences"] == 0
