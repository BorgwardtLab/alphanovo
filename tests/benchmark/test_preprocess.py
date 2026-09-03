from unittest import mock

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
    """The nine-species CLI is the reproducible entry point: one HDF per MGF (M3)."""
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
