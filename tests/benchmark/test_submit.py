from pathlib import Path
from unittest import mock

import pytest
import typer
from typer.testing import CliRunner

from experiments.benchmark.registry import DEFAULT_RUNTAG, DatasetCell, ModelSpec
from experiments.benchmark.submit import (
    DATASETS_YAML,
    DEFAULT_CONCURRENCY,
    DEFAULT_CPUS,
    DEFAULT_GRES,
    DEFAULT_MEM,
    DEFAULT_TIMEOUT,
    MODELS_YAML,
    _build_matrix,
    app,
    build_sbatch,
)

runner = CliRunner()


def test_sbatch_has_coc_knobs():
    text = build_sbatch(
        jobs=["AlphaNovo:nine_species", "Casanovo:nine_species:Homo_sapiens"],
        nice=10000,
        partition="p.hpcl91",
        concurrency=8,
    )
    assert "--nice=10000" in text
    assert "--array=0-1%8" in text
    assert "p.hpcl91" in text
    assert "gpu:h100:1" in text
    assert "--qos=normal" in text
    assert "--time=08:00:00" in text
    assert f"--cpus-per-task={DEFAULT_CPUS}" in text
    assert f"--mem={DEFAULT_MEM}" in text
    assert f"--gres={DEFAULT_GRES}" in text


def test_sbatch_gres_override():
    """gres is configurable so arrays can target any-GPU partitions (e.g. L40S on p.hpcl93)."""
    text = build_sbatch(jobs=["AlphaNovo:c"], nice=1, partition="p.hpcl91,p.hpcl93", concurrency=4, gres="gpu:1")
    assert "--gres=gpu:1" in text
    assert "--gres=gpu:h100:1" not in text


def test_sbatch_resource_overrides():
    text = build_sbatch(
        jobs=["AlphaNovo:c"],
        nice=1,
        partition="p.hpcl91",
        concurrency=4,
        cpus=6,
        mem="120G",
        gres="gpu:1",
        timeout="12:34:00",
    )
    assert "--cpus-per-task=6" in text
    assert "--mem=120G" in text
    assert "--gres=gpu:1" in text
    assert "--time=12:34:00" in text


def test_sbatch_array_bounds():
    text = build_sbatch(jobs=["A:c1", "B:c2", "C:c3"], nice=5000, partition="p.hpcl94g", concurrency=4)
    assert "--array=0-2%4" in text
    assert "p.hpcl94g" in text
    assert "--nice=5000" in text


def test_sbatch_cd_to_repo_root():
    text = build_sbatch(jobs=["AlphaNovo:nine_species"], nice=10000, partition="p.hpcl91", concurrency=8)
    assert "cd " in text
    assert "REPO_ROOT" in text


def test_sbatch_case_dispatch_indexes_jobs():
    text = build_sbatch(
        jobs=["AlphaNovo:nine_species", "Casanovo:nine_species:Homo_sapiens"],
        nice=10000,
        partition="p.hpcl91",
        concurrency=8,
    )
    assert "AlphaNovo:nine_species" in text
    assert "Casanovo:nine_species:Homo_sapiens" in text
    assert "case $SLURM_ARRAY_TASK_ID" in text


def test_sbatch_dispatch_uses_module_invocation():
    """Dispatch must run as ``-m experiments.benchmark.submit`` so repo-root imports resolve.

    Invoking by file path (``python experiments/benchmark/submit.py``) puts the script's
    own dir on sys.path[0] instead of the repo root, breaking ``from experiments...`` imports.
    """
    text = build_sbatch(
        jobs=["AlphaNovo:nine_species"],
        nice=1,
        partition="p.hpcl91",
        concurrency=1,
        log_dir="/tmp/logs",  # noqa: S108
    )
    assert "python -m experiments.benchmark.submit dispatch" in text
    assert "submit.py dispatch" not in text
    assert "#SBATCH --output=/tmp/logs/wave_%A_%a.out" in text


def test_unknown_model_raises():
    """Test that an unknown model name raises typer.BadParameter."""
    with pytest.raises(typer.BadParameter, match="Unknown model"):
        _build_matrix(
            MODELS_YAML,
            DATASETS_YAML,
            tier=None,
            model_filter=["NonexistentModel"],
            cell_filter=None,
        )


def test_unknown_cell_raises():
    """Test that an unknown cell key raises typer.BadParameter."""
    with pytest.raises(typer.BadParameter, match="Unknown cell"):
        _build_matrix(
            MODELS_YAML,
            DATASETS_YAML,
            tier=None,
            model_filter=None,
            cell_filter=["nonexistent_cell"],
        )


def test_matrix_omits_unregistered_cells():
    with pytest.raises(typer.BadParameter, match="Unknown cell"):
        _build_matrix(
            MODELS_YAML,
            DATASETS_YAML,
            tier=None,
            model_filter=["AlphaNovo"],
            cell_filter=["nine_species", "nine_v2_maximal_deleaked"],
        )


def test_dry_run_no_submit(tmp_path):
    """Test that --dry-run does not call subprocess.run."""
    with (
        mock.patch("experiments.benchmark.submit.subprocess.run") as mock_run,
        mock.patch("experiments.benchmark.submit.bench_root", return_value=tmp_path),
    ):
        result = runner.invoke(
            app,
            [
                "run",
                "--dry-run",
                "--models",
                "AlphaNovo",
                "--cells",
                "nine_species",
            ],
        )
        assert result.exit_code == 0
        assert mock_run.call_count == 0
        script = (tmp_path / "submit.sh").read_text()
        assert f"RUNTAG={DEFAULT_RUNTAG}" in script
        assert f"--cpus-per-task={DEFAULT_CPUS}" in script
        assert f"--mem={DEFAULT_MEM}" in script
        assert f"--gres={DEFAULT_GRES}" in script
        assert f"--time={DEFAULT_TIMEOUT}" in script
        assert f"%{DEFAULT_CONCURRENCY}" in script


def test_run_cli_forwards_resource_overrides(tmp_path):
    with (
        mock.patch("experiments.benchmark.submit.subprocess.run") as submit,
        mock.patch("experiments.benchmark.submit.bench_root", return_value=tmp_path),
    ):
        result = runner.invoke(
            app,
            [
                "run",
                "--dry-run",
                "--models",
                "AlphaNovo",
                "--cells",
                "nine_species",
                "--cpus",
                "6",
                "--mem",
                "120G",
                "--gres",
                "gpu:1",
                "--timeout",
                "12:34:00",
            ],
        )

    assert result.exit_code == 0
    submit.assert_not_called()
    script = (tmp_path / "submit.sh").read_text()
    assert "--cpus-per-task=6" in script
    assert "--mem=120G" in script
    assert "--gres=gpu:1" in script
    assert "--time=12:34:00" in script


def _write_mgf(path: Path, spectra: int) -> None:
    path.write_text("BEGIN IONS\nEND IONS\n" * spectra)


def _model(
    name: str,
    kind: str,
    *,
    checkpoint_overrides: tuple[tuple[str, str], ...] = (),
    source_root_overrides: tuple[tuple[str, str], ...] = (),
    source_revision_overrides: tuple[tuple[str, str], ...] = (),
    multi_objective_cells: tuple[str, ...] = (),
    min_spectra: int | None = None,
) -> ModelSpec:
    return ModelSpec(
        name=name,
        kind=kind,
        tier=1,
        output_format="csv",
        score_sub=None,
        env=None,
        checkpoint="/model.ckpt",
        run_cmd="runner {mgf} {out} {ckpt}" if kind == "competitor" else None,
        n_beams=10 if kind == "alphanovo" else None,
        prediction_method="constrained" if kind == "alphanovo" else None,
        num_return_sequences=1 if kind == "alphanovo" else None,
        batch_size=32 if kind == "alphanovo" else None,
        checkpoint_overrides=checkpoint_overrides,
        source_root_overrides=source_root_overrides,
        source_revision_overrides=source_revision_overrides,
        multi_objective_cells=multi_objective_cells,
        min_spectra=min_spectra,
    )


def _cell(tmp_path: Path, *, execution: str = "direct") -> DatasetCell:
    hdf = tmp_path / "hdf"
    mgf = tmp_path / "mgf"
    hdf.mkdir(exist_ok=True)
    mgf.mkdir(exist_ok=True)
    return DatasetCell(
        "cell",
        "species",
        hdf,
        mgf,
        execution=execution,
        source_cell="source" if execution == "derived" else None,
    )


def test_competitor_matrix_fans_out_species_while_alphanovo_stays_per_cell(tmp_path):
    mgf = tmp_path / "mgf"
    mgf.mkdir()
    (mgf / "Homo_sapiens.mgf").touch()
    (mgf / "Mus_musculus.mgf").touch()
    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        """
models:
  AlphaNovo:
    kind: alphanovo
    tier: 1
    output_format: alphanovo
    score_sub: null
    env: null
    checkpoint: /model.ckpt
    n_beams: 10
    prediction_method: constrained
    num_return_sequences: 1
    batch_size: 32
  Rival:
    kind: competitor
    tier: 1
    output_format: csv
    score_sub: rival
    env: rival
    checkpoint: /rival.ckpt
    run_cmd: runner {mgf} {out} {ckpt}
"""
    )
    datasets_yaml = tmp_path / "datasets.yaml"
    datasets_yaml.write_text(
        f"""
root: {tmp_path}
cells:
  direct:
    species_set: species
    variant: leaked
    execution: direct
    hdf_dir: hdf
    mgf_dir: mgf
  derived:
    species_set: species
    variant: derived
    execution: derived
    source_cell: direct
    hdf_dir: hdf
    mgf_dir: mgf
"""
    )

    jobs = _build_matrix(
        models_yaml,
        datasets_yaml,
        tier=None,
        model_filter=None,
        cell_filter=None,
    )

    assert jobs == [
        "AlphaNovo:direct",
        "Rival:direct:Homo_sapiens",
        "Rival:direct:Mus_musculus",
    ]


def test_dispatch_routes_exact_competitor_species(tmp_path):
    cell = _cell(tmp_path)
    (cell.mgf_dir / "Homo_sapiens.mgf").touch()
    model = _model("Rival", "competitor")
    with (
        mock.patch("experiments.benchmark.submit.load_models", return_value={model.name: model}),
        mock.patch("experiments.benchmark.submit.load_datasets", return_value={cell.key: cell}),
        mock.patch("experiments.benchmark.submit.bench_root", return_value=tmp_path),
        mock.patch("experiments.benchmark.submit.build_run_command", return_value=["runner"]) as build,
        mock.patch("experiments.benchmark.submit.subprocess.run") as run_command,
    ):
        result = runner.invoke(app, ["dispatch", "Rival:cell:Homo_sapiens"])

    assert result.exit_code == 0
    build.assert_called_once_with(
        model,
        cell.mgf_dir / "Homo_sapiens.mgf",
        tmp_path / "predictions" / "Rival" / "cell" / "Homo_sapiens.csv",
    )
    run_command.assert_called_once_with(["runner"], check=True)


def test_dispatch_preserves_legacy_whole_cell_competitor_route(tmp_path):
    cell = _cell(tmp_path)
    model = _model("Rival", "competitor")
    commands = [["runner", "one"], ["runner", "two"]]
    with (
        mock.patch("experiments.benchmark.submit.load_models", return_value={model.name: model}),
        mock.patch("experiments.benchmark.submit.load_datasets", return_value={cell.key: cell}),
        mock.patch("experiments.benchmark.submit.bench_root", return_value=tmp_path),
        mock.patch("experiments.benchmark.submit.build_run_commands", return_value=commands),
        mock.patch("experiments.benchmark.submit.subprocess.run") as run_command,
    ):
        result = runner.invoke(app, ["dispatch", "Rival:cell"])

    assert result.exit_code == 0
    assert run_command.call_args_list == [mock.call(command, check=True) for command in commands]


def test_dispatch_rejects_non_exact_identifier():
    result = runner.invoke(app, ["dispatch", "Rival:cell:Homo_sapiens:extra"])

    assert result.exit_code != 0
    assert "Expected model:cell or model:cell:species" in result.output


def test_dispatch_rejects_derived_cell(tmp_path):
    cell = _cell(tmp_path, execution="derived")
    model = _model("AlphaNovo", "alphanovo")
    with (
        mock.patch("experiments.benchmark.submit.load_models", return_value={model.name: model}),
        mock.patch("experiments.benchmark.submit.load_datasets", return_value={cell.key: cell}),
        mock.patch("experiments.benchmark.submit.run_alphanovo_cell") as run_alphanovo,
    ):
        result = runner.invoke(app, ["dispatch", "AlphaNovo:cell"])

    assert result.exit_code != 0
    assert "derived from" in result.output
    run_alphanovo.assert_not_called()


def test_dispatch_forwards_tracked_alphanovo_settings(tmp_path):
    cell = _cell(tmp_path)
    model = _model(
        "AlphaNovo",
        "alphanovo",
        checkpoint_overrides=(("cell", "/cell.ckpt"),),
        source_root_overrides=(("cell", "/source"),),
        source_revision_overrides=(("cell", "a" * 40),),
        multi_objective_cells=("cell",),
    )
    with (
        mock.patch("experiments.benchmark.submit.load_models", return_value={model.name: model}),
        mock.patch("experiments.benchmark.submit.load_datasets", return_value={cell.key: cell}),
        mock.patch("experiments.benchmark.submit.bench_root", return_value=tmp_path),
        mock.patch("experiments.benchmark.submit.run_alphanovo_cell") as run_alphanovo,
    ):
        result = runner.invoke(app, ["dispatch", "AlphaNovo:cell"])

    assert result.exit_code == 0
    run_alphanovo.assert_called_once_with(
        cell,
        "/cell.ckpt",
        tmp_path / "predictions" / "AlphaNovo" / "cell",
        submit=True,
        n_beams=10,
        prediction_method="constrained",
        num_return_sequences=1,
        batch_size=32,
        source_root="/source",
        source_revision="a" * 40,
        multi_objective=True,
    )


def test_dispatch_forwards_tracked_alphanovo_settings_to_exact_species(tmp_path):
    cell = _cell(tmp_path)
    assert cell.hdf_dir is not None
    (cell.hdf_dir / "Homo_sapiens.hdf").touch()
    (cell.mgf_dir / "Homo_sapiens.mgf").touch()
    model = _model(
        "AlphaNovo",
        "alphanovo",
        checkpoint_overrides=(("cell", "/cell.ckpt"),),
        source_root_overrides=(("cell", "/source"),),
        source_revision_overrides=(("cell", "a" * 40),),
        multi_objective_cells=("cell",),
    )
    with (
        mock.patch("experiments.benchmark.submit.load_models", return_value={model.name: model}),
        mock.patch("experiments.benchmark.submit.load_datasets", return_value={cell.key: cell}),
        mock.patch("experiments.benchmark.submit.bench_root", return_value=tmp_path),
        mock.patch("experiments.benchmark.submit.run_alphanovo_species") as run_alphanovo,
    ):
        result = runner.invoke(app, ["dispatch", "AlphaNovo:cell:Homo_sapiens"])

    assert result.exit_code == 0
    run_alphanovo.assert_called_once_with(
        cell,
        "Homo_sapiens",
        "/cell.ckpt",
        tmp_path / "predictions" / "AlphaNovo" / "cell",
        n_beams=10,
        prediction_method="constrained",
        num_return_sequences=1,
        batch_size=32,
        source_root="/source",
        source_revision="a" * 40,
        multi_objective=True,
    )


def test_min_spectra_gates_matrix_per_species(tmp_path):
    """A declared spectrum floor drops only the species below it, not the whole cell.

    RNoVA's stage-4 n-gram null raises unless its 1%-FDR survivors cover every n-gram
    length 6-15, which small inputs cannot supply. The floor must therefore be applied
    per species, and must not touch a model that declares none.
    """
    mgf = tmp_path / "mgf"
    mgf.mkdir()
    _write_mgf(mgf / "deep.mgf", 400)
    _write_mgf(mgf / "shallow.mgf", 399)
    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        """
models:
  Floored:
    kind: competitor
    tier: 1
    output_format: csv
    score_sub: rival
    env: rival
    checkpoint: /rival.ckpt
    min_spectra: 400
    run_cmd: runner {mgf} {out} {ckpt}
  Unfloored:
    kind: competitor
    tier: 1
    output_format: csv
    score_sub: rival
    env: rival
    checkpoint: /rival.ckpt
    run_cmd: runner {mgf} {out} {ckpt}
"""
    )
    datasets_yaml = tmp_path / "datasets.yaml"
    datasets_yaml.write_text(
        f"""
root: {tmp_path}
cells:
  direct:
    species_set: species
    variant: leaked
    execution: direct
    hdf_dir: hdf
    mgf_dir: mgf
"""
    )

    jobs = _build_matrix(
        models_yaml,
        datasets_yaml,
        tier=None,
        model_filter=None,
        cell_filter=None,
    )

    assert jobs == [
        "Floored:direct:deep",
        "Unfloored:direct:deep",
        "Unfloored:direct:shallow",
    ]


def test_dispatch_refuses_species_below_min_spectra(tmp_path):
    cell = _cell(tmp_path)
    _write_mgf(cell.mgf_dir / "shallow.mgf", 399)
    model = _model("Floored", "competitor", min_spectra=400)
    with (
        mock.patch("experiments.benchmark.submit.load_models", return_value={model.name: model}),
        mock.patch("experiments.benchmark.submit.load_datasets", return_value={cell.key: cell}),
        mock.patch("experiments.benchmark.submit.bench_root", return_value=tmp_path),
        mock.patch("experiments.benchmark.submit.subprocess.run") as run_command,
    ):
        result = runner.invoke(app, ["dispatch", "Floored:cell:shallow"])

    assert result.exit_code != 0
    assert "at least 400 spectra" in result.output
    run_command.assert_not_called()


def test_dispatch_runs_species_at_the_min_spectra_boundary(tmp_path):
    cell = _cell(tmp_path)
    _write_mgf(cell.mgf_dir / "deep.mgf", 400)
    model = _model("Floored", "competitor", min_spectra=400)
    with (
        mock.patch("experiments.benchmark.submit.load_models", return_value={model.name: model}),
        mock.patch("experiments.benchmark.submit.load_datasets", return_value={cell.key: cell}),
        mock.patch("experiments.benchmark.submit.bench_root", return_value=tmp_path),
        mock.patch("experiments.benchmark.submit.build_run_command", return_value=["runner"]),
        mock.patch("experiments.benchmark.submit.subprocess.run") as run_command,
    ):
        result = runner.invoke(app, ["dispatch", "Floored:cell:deep"])

    assert result.exit_code == 0
    run_command.assert_called_once_with(["runner"], check=True)
