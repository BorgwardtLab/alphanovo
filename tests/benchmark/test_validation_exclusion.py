import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from experiments.benchmark.validation_exclusion import (
    filename_belongs_to_excluded_species,
    materialize_validation_input_view,
)


@pytest.mark.parametrize(
    "filename",
    [
        "Monodelphis_domestica.mgf",
        "Monodelphis_domestica.hdf",
        "MONODELPHIS-DOMESTICA.HDF",
        "Monodelphis_domestica_0.hdf",
        "monodelphis-domestica_27.HDF",
    ],
)
def test_filename_belongs_to_excluded_species_exact_names_and_hdf_shards(filename: str):
    assert filename_belongs_to_excluded_species(filename, ("Monodelphis-domestica",))


@pytest.mark.parametrize(
    "filename",
    [
        "Monodelphis_domesticae.mgf",
        "Monodelphis_domesticae_0.hdf",
        "Other_Monodelphis_domestica.hdf",
        "Monodelphis_domestica_backup.hdf",
        "Monodelphis_domestica_0.mgf",
    ],
)
def test_filename_belongs_to_excluded_species_rejects_lookalikes(filename: str):
    assert not filename_belongs_to_excluded_species(filename, ("monodelphis_domestica",))


def test_materializes_deterministic_absolute_symlinks_and_complete_audit(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    for name in (
        "Zea-mays.mgf",
        "Monodelphis_domestica.mgf",
        "Arabidopsis_thaliana.hdf",
        "Monodelphis-domestica_2.hdf",
        ".Monodelphis_domestica_3.hdf",
    ):
        (source / name).write_text(name)

    destination = tmp_path / "generation" / "inputs"
    audit = materialize_validation_input_view(
        source,
        destination,
        ("MONODELPHIS-DOMESTICA",),
    )

    assert audit.source == source.resolve()
    assert audit.destination == destination.resolve()
    assert audit.included_filenames == ("Arabidopsis_thaliana.hdf", "Zea-mays.mgf")
    assert audit.included_targets == tuple((source / name).resolve() for name in audit.included_filenames)
    assert audit.excluded_filenames == (
        "Monodelphis-domestica_2.hdf",
        "Monodelphis_domestica.mgf",
    )
    assert audit.excluded_targets == tuple((source / name).resolve() for name in audit.excluded_filenames)
    assert audit.normalized_exclusions == ("monodelphis_domestica",)
    assert sorted(path.name for path in destination.iterdir()) == list(audit.included_filenames)
    assert not (destination / ".Monodelphis_domestica_3.hdf").exists()
    for name, target in zip(audit.included_filenames, audit.included_targets, strict=True):
        link = destination / name
        assert link.is_symlink()
        assert Path(link.readlink()).is_absolute()
        assert link.readlink() == target

    payload = audit.as_dict()
    assert payload == {
        "source": str(source.resolve()),
        "destination": str(destination.resolve()),
        "included_filenames": list(audit.included_filenames),
        "included_targets": [str(path) for path in audit.included_targets],
        "excluded_filenames": list(audit.excluded_filenames),
        "excluded_targets": [str(path) for path in audit.excluded_targets],
        "normalized_exclusions": ["monodelphis_domestica"],
    }
    assert json.loads(json.dumps(payload)) == payload
    with pytest.raises(FrozenInstanceError):
        audit.source = tmp_path  # type: ignore[misc]


def test_rejects_duplicate_canonical_exclusions_before_creating_destination(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "Zea_mays.mgf").touch()
    destination = tmp_path / "destination"

    with pytest.raises(ValueError, match="duplicate canonical"):
        materialize_validation_input_view(
            source,
            destination,
            ("Monodelphis-domestica", "MONODELPHIS_DOMESTICA"),
        )

    assert not destination.exists()


def test_rejects_absent_source_directory(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="source directory"):
        materialize_validation_input_view(
            tmp_path / "missing",
            tmp_path / "destination",
            ("Monodelphis_domestica",),
        )


def test_rejects_preexisting_destination(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "Zea_mays.mgf").touch()
    destination = tmp_path / "destination"
    destination.mkdir()

    with pytest.raises(FileExistsError, match="must be fresh"):
        materialize_validation_input_view(source, destination, ())


def test_rejects_exclusion_absent_from_source_without_staging_files(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "Zea_mays.mgf").touch()
    destination = tmp_path / "destination"

    with pytest.raises(ValueError, match="absent.*monodelphis_domestica"):
        materialize_validation_input_view(source, destination, ("Monodelphis_domestica",))

    assert not destination.exists()


def test_rejects_view_with_no_included_files(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "Monodelphis_domestica.hdf").touch()

    with pytest.raises(ValueError, match="no included files"):
        materialize_validation_input_view(
            source,
            tmp_path / "destination",
            ("Monodelphis_domestica",),
        )


def test_rejects_empty_included_mgf_set_even_when_an_hdf_is_included(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "Monodelphis_domestica.mgf").touch()
    (source / "Zea_mays.hdf").touch()

    with pytest.raises(ValueError, match="no included MGF"):
        materialize_validation_input_view(
            source,
            tmp_path / "destination",
            ("Monodelphis_domestica",),
        )
