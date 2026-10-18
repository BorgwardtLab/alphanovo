from unittest import mock

import pytest
from typer.testing import CliRunner

from experiments.benchmark.preprocess import app, map_five_leaked_shards

runner = CliRunner()


def test_shard_map_groups_by_species(tmp_path):
    for n in ["Chromera_Velia_0.hdf", "Chromera_Velia_1.hdf", "N_crassa_0.hdf"]:
        (tmp_path / n).touch()
    m = map_five_leaked_shards(tmp_path)
    assert set(m) == {"Chromera_Velia", "N_crassa"}
    assert len(m["Chromera_Velia"]) == 2


def test_nine_species_cli_converts_each_mgf(tmp_path):
    """Each species MGF maps to the same-stem AlphaNovo reference HDF."""
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    hdf_dir = tmp_path / "hdf"
    for stem in ["Apis-mellifera", "Vigna-mungo"]:
        (mgf_dir / f"{stem}.mgf").write_text("BEGIN IONS\nEND IONS\n")

    with mock.patch("experiments.benchmark.preprocess.mgf_to_hdf") as conv:
        result = runner.invoke(app, ["nine-species", str(mgf_dir), str(hdf_dir)])

    assert result.exit_code == 0, result.output
    converted = {call.args[0].name for call in conv.call_args_list}
    assert converted == {"Apis-mellifera.mgf", "Vigna-mungo.mgf"}


def test_nine_species_cli_fails_loudly_on_empty_dir(tmp_path):
    """No MGFs in the source dir must fail, not silently produce nothing."""
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    result = runner.invoke(app, ["nine-species", str(mgf_dir), str(tmp_path / "hdf")])
    assert result.exit_code != 0


@pytest.fixture
def retry_cell(tmp_path):
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    for stem in ("Apis-mellifera", "Vigna-mungo"):
        (mgf_dir / f"{stem}.mgf").write_text("BEGIN IONS\nEND IONS\n")
    completed = hdf_dir / "Apis-mellifera.hdf"
    completed.write_bytes(b"completed reference")
    return mgf_dir, hdf_dir, completed


def test_batch_retry_keeps_completed_hdf_and_retries_failed_new_conversion(retry_cell, monkeypatch):
    mgf_dir, hdf_dir, completed = retry_cell
    failed_output = hdf_dir / "Vigna-mungo.hdf"
    attempts = []

    def convert(source, destination):
        attempts.append((source, destination))
        destination.write_bytes(b"partial reference" if len(attempts) == 1 else b"completed retry")
        if len(attempts) == 1:
            raise ValueError("invalid input reference annotations")
        return destination

    monkeypatch.setattr("experiments.benchmark.preprocess.mgf_to_hdf", convert)
    argv = ["nine-species", str(mgf_dir), str(hdf_dir), "--skip-existing"]

    failed = runner.invoke(app, argv)

    assert failed.exit_code != 0
    assert "invalid input reference annotations" in str(failed.exception)
    assert f"Failed to convert {mgf_dir / 'Vigna-mungo.mgf'}" in failed.output
    assert completed.read_bytes() == b"completed reference"
    assert not failed_output.exists()
    assert attempts == [(mgf_dir / "Vigna-mungo.mgf", failed_output)]

    retried = runner.invoke(app, argv)

    assert retried.exit_code == 0, retried.exception
    assert completed.read_bytes() == b"completed reference"
    assert failed_output.read_bytes() == b"completed retry"
    assert attempts == [(mgf_dir / "Vigna-mungo.mgf", failed_output)] * 2


def test_failed_default_overwrite_does_not_delete_preexisting_hdf(retry_cell, monkeypatch):
    mgf_dir, hdf_dir, completed = retry_cell

    def failed_overwrite(_source, destination):
        destination.write_bytes(b"failed overwrite")
        raise ValueError("failed conversion")

    monkeypatch.setattr("experiments.benchmark.preprocess.mgf_to_hdf", failed_overwrite)

    result = runner.invoke(app, ["nine-species", str(mgf_dir), str(hdf_dir)])

    assert result.exit_code != 0
    assert "failed conversion" in str(result.exception)
    assert completed.read_bytes() == b"failed overwrite"
    assert not (hdf_dir / "Vigna-mungo.hdf").exists()
