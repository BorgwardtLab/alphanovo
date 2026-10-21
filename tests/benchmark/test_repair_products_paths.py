import os

import pytest
from typer.testing import CliRunner

from experiments.benchmark import repair_products


@pytest.fixture
def configuration(tmp_path):
    path = tmp_path / "config" / "rebuild.yaml"
    path.parent.mkdir()
    path.write_text("""paths:
  data: ../data
  output: ../products
workers: 2
environment:
  BENCHMARK_SUITE_ROOT: ${paths.data}
phases:
  score:
    - module: experiments.benchmark.score_cell
      arguments: [five_deleaked]
  panels:
    - module: experiments.benchmark.figures
      arguments: [catalog, --figure-dir, '${paths.output}/panels']
""")
    return path


def test_config_paths_resolve_from_file_and_keep_interpolations(configuration, tmp_path):
    settings = repair_products.load_config(configuration)

    assert settings["paths"] == {"data": str(tmp_path / "data"), "output": str(tmp_path / "products")}
    assert settings["environment"]["BENCHMARK_SUITE_ROOT"] == str(tmp_path / "data")
    assert settings["phases"]["panels"][0]["arguments"][-1] == str(tmp_path / "products/panels")


def test_rebuild_uses_configured_order_and_reruns_existing_outputs(configuration, tmp_path, monkeypatch):
    observed = []
    monkeypatch.setenv("BENCHMARK_SUITE_ROOT", "unchanged-before-run")
    monkeypatch.setattr(
        repair_products,
        "_execute_parallel",
        lambda commands, directory, workers: observed.append((commands, directory, workers)),
    )
    runner = CliRunner()
    for _ in range(2):
        result = runner.invoke(repair_products.app, ["--config", str(configuration)])
        assert result.exit_code == 0, result.output

    assert [calls[0][0][2] for calls in observed] == [
        "experiments.benchmark.score_cell",
        "experiments.benchmark.figures",
    ] * 2
    assert observed[1][0][0][-1] == str(tmp_path / "products/panels")
    assert all(workers == 2 for _, _, workers in observed)


def test_unknown_phase_fails_before_output_is_created(configuration, tmp_path):
    result = CliRunner().invoke(repair_products.app, ["--config", str(configuration), "--phase", "missing"])

    assert result.exit_code != 0
    assert not (tmp_path / "products").exists()


def test_failed_subprocess_stops_the_rebuild(configuration, monkeypatch):
    monkeypatch.setenv("BENCHMARK_SUITE_ROOT", "original")

    def fail(*args, **kwargs):
        raise RuntimeError("scoring failed")

    monkeypatch.setattr(repair_products, "_execute_parallel", fail)
    result = CliRunner().invoke(repair_products.app, ["--config", str(configuration)])

    assert result.exit_code != 0
    assert str(result.exception) == "scoring failed"
    assert os.environ["BENCHMARK_SUITE_ROOT"] == "original"
