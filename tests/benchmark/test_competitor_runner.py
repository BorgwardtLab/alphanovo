import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.benchmark.instanovo_output import _validate as _validate_instanovo_output
from experiments.benchmark.models.competitor_runner import (
    build_run_command,
    build_run_commands,
    output_ext,
    run_commands_allowing_progress,
)
from experiments.benchmark.registry import DatasetCell, ModelSpec, load_models


def _write_executable(path: Path, body: str) -> None:
    path.write_text(f"#!/usr/bin/env bash\nset -euo pipefail\n{body}")
    path.chmod(0o755)


def _write_instanovo_python(path: Path) -> None:
    _write_executable(
        path,
        """if [[ "$1" == "-m" && "$2" == "experiments.benchmark.instanovo_output" ]]; then
  exec "$REAL_PYTHON" "$@"
fi
printf 'weights=%s\n' "${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-}" > "$ARGS_LOG"
printf 'seed=%s\n' "$INSTANOVO_SEED" >> "$ARGS_LOG"
printf '%s\n' "$@" >> "$ARGS_LOG"
previous=
for argument in "$@"; do
  if [[ "$previous" == "--output-path" ]]; then
    output=$argument
  fi
  previous=$argument
done
printf 'prediction\n' > "$output"
for ((row = 0; row < ${PREDICTION_ROWS:-0}; row++)); do
  printf 'PEPTIDE\n' >> "$output"
done
exit "${PREDICTION_EXIT_CODE:-0}"
""",
    )


def test_run_commands_reports_failure_after_later_species_progress(tmp_path):
    marker = tmp_path / "later-species-ran"
    commands = [
        [sys.executable, "-c", "raise SystemExit(7)"],
        [sys.executable, "-c", "from pathlib import Path; Path(__import__('sys').argv[1]).touch()", str(marker)],
    ]

    returncode = run_commands_allowing_progress(commands)

    assert returncode != 0
    assert marker.exists()


def test_instanovo_output_validation_rejects_nonempty_truncated_csv(tmp_path):
    mgf = tmp_path / "source.mgf"
    mgf.write_text("BEGIN IONS\nEND IONS\n" * 2)
    prediction = tmp_path / "prediction.csv"
    prediction.write_text("prediction\nPEPTIDE\n")

    valid, detail = _validate_instanovo_output(mgf, prediction)

    assert valid is False
    assert "1 data rows, expected 2 spectra" in detail


def test_instanovo_output_validation_rejects_malformed_csv(tmp_path):
    mgf = tmp_path / "source.mgf"
    mgf.write_text("BEGIN IONS\nEND IONS\n")
    prediction = tmp_path / "prediction.csv"
    prediction.write_text('prediction\n"unterminated\n')

    valid, _ = _validate_instanovo_output(mgf, prediction)

    assert valid is False


def test_missing_run_cmd_raises(tmp_path):
    model = ModelSpec("X", "competitor", 1, "csv", None, "myenv", None)
    cell = DatasetCell("c", "nine", None, tmp_path)
    with pytest.raises(ValueError, match="missing run_cmd/env"):
        build_run_commands(model, cell, tmp_path / "preds")


def test_missing_env_raises(tmp_path):
    model = ModelSpec("X", "competitor", 1, "csv", None, None, None, run_cmd="x {mgf} {out}")
    cell = DatasetCell("c", "nine", None, tmp_path)
    with pytest.raises(ValueError, match="missing run_cmd/env"):
        build_run_commands(model, cell, tmp_path / "preds")


def test_checkpoint_placeholder_requires_configured_checkpoint(tmp_path):
    model = ModelSpec(
        "X",
        "competitor",
        1,
        "csv",
        None,
        "myenv",
        None,
        run_cmd="runner {mgf} {out} {ckpt}",
    )

    with pytest.raises(ValueError, match="missing checkpoint"):
        build_run_command(model, tmp_path / "input.mgf", tmp_path / "output.csv")


def test_competitor_shell_preserves_activated_python(tmp_path):
    environment = tmp_path / "author-bin"
    environment.mkdir()
    python = environment / "python"
    python.symlink_to(sys.executable)
    interloper = tmp_path / "host-bin"
    interloper.mkdir()
    _write_executable(interloper / "python", "echo unexpected-host-python\n")
    startup = tmp_path / "shell-startup"
    startup.write_text(f'if shopt -q login_shell; then export PATH="{interloper}:$PATH"; fi\n')
    model = ModelSpec(
        "Rival",
        "competitor",
        1,
        "csv",
        None,
        "native",
        None,
        run_cmd="python -c 'import sys; print(sys.executable)'",
    )
    command = build_run_command(model, tmp_path / "input.mgf", tmp_path / "output.csv")
    result = subprocess.run(  # noqa: S603 - exercise the actual downstream shell with isolated startup state
        command[command.index("bash") :],
        env=os.environ | {"PATH": f"{environment}:{os.environ['PATH']}", "BASH_ENV": str(startup)},
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.strip() == str(python)


@pytest.mark.parametrize("as_is", [False, True])
def test_competitor_command_runs_directly_with_quoted_checkpoints(tmp_path, as_is):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(
        bin_dir / "pixi",
        """[[ "$1" == run && "$2" == --frozen && "$3" == --no-install ]]
shift 3
if [[ "$EXPECT_AS_IS" == true ]]; then
  [[ "$1" == --as-is ]]
  shift
fi
[[ "$1" == --manifest-path && "$2" == experiments/benchmark/envs/pixi.toml ]]
[[ "$3" == --environment && "$4" == native ]]
shift 4
exec "$@"
""",
    )
    checkpoint = tmp_path / "model with spaces.ckpt"
    auxiliary = tmp_path / "base 'model'.ckpt"
    mgf = tmp_path / "input spectra.mgf"
    out = tmp_path / "output predictions.csv"
    model = ModelSpec(
        "Rival",
        "competitor",
        1,
        "csv",
        None,
        "native",
        str(checkpoint),
        run_cmd="printf '%s\\n' {mgf} {ckpt} {base_ckpt} > {out}",
        auxiliary_checkpoints=(("base_ckpt", str(auxiliary)),),
        pixi_as_is=as_is,
    )

    subprocess.run(  # noqa: S603 - exercise the generated argv against an isolated pixi executable
        build_run_command(model, mgf, out),
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "EXPECT_AS_IS": str(as_is).lower(),
        },
        check=True,
    )

    assert out.read_text().splitlines() == [str(mgf), str(checkpoint), str(auxiliary)]


def test_environment_owned_checkpoint_needs_no_placeholder(tmp_path):
    model = ModelSpec(
        "RNoVA",
        "competitor",
        3,
        "csv",
        "instanovo",
        "rnova",
        None,
        run_cmd="runner {mgf} {out}",
    )

    command = build_run_command(model, tmp_path / "input.mgf", tmp_path / "output.csv")

    assert command[-1] == f"runner {tmp_path / 'input.mgf'} {tmp_path / 'output.csv'}"


def test_inapplicable_checkpoint_cell_raises(tmp_path):
    model = ModelSpec(
        "FoldModel",
        "competitor",
        1,
        "csv",
        "instanovo",
        "instanovo",
        "ckpt",
        run_cmd="runner {mgf} {out}",
        applicable_cells=("five_deleaked",),
    )
    cell = DatasetCell("nine_species", "nine", None, tmp_path)

    with pytest.raises(ValueError, match="not applicable"):
        build_run_commands(model, cell, tmp_path / "preds")


def test_commands_sorted_by_species(tmp_path):
    mgf = tmp_path / "mgf"
    mgf.mkdir()
    for name in ["zebra.mgf", "alpha.mgf", "mouse.mgf"]:
        (mgf / name).touch()
    cell = DatasetCell("c", "nine", None, mgf)
    model = ModelSpec(
        "Casanovo",
        "competitor",
        1,
        "tsv",
        "casanovo",
        "casanovo",
        "ck.ckpt",
        run_cmd="casanovo sequence -o {out} --model {ckpt} {mgf}",
    )
    cmds = build_run_commands(model, cell, tmp_path / "preds")
    assert len(cmds) == 3
    assert "alpha" in " ".join(cmds[0])
    assert "mouse" in " ".join(cmds[1])
    assert "zebra" in " ".join(cmds[2])


def test_every_registry_run_cmd_survives_formatting(tmp_path):
    """Guard the str.format collision: a bare ``${var%.ext}`` in a run_cmd reads as a
    format field and raises KeyError, so every registered run_cmd must interpolate."""
    for model in load_models(Path("experiments/benchmark/config/models.yaml")).values():
        if not model.run_cmd:
            continue
        cmd = build_run_command(model, tmp_path / "s.mgf", tmp_path / f"s.{output_ext(model)}")
        assert "{out}" not in cmd[-1]
        assert "{mgf}" not in cmd[-1]


def test_casanovo_runner_preserves_completed_output_when_rerun_fails(tmp_path):
    """A failed Casanovo rerun must not delete its last complete prediction."""
    model = load_models(Path("experiments/benchmark/config/models.yaml"))["Casanovo"]
    out = tmp_path / "H.-sapiens.mztab"
    log = tmp_path / "H.-sapiens.log"
    out.write_text("complete-old\n")
    log.write_text("complete-old-log\n")

    inner = build_run_command(model, tmp_path / "H.-sapiens.mgf", out)[-1]
    stub = tmp_path / "casanovo"
    stub.write_text("#!/bin/bash\nexit 7\n")
    stub.chmod(0o755)
    result = subprocess.run(  # noqa: S603
        ["bash", "-c", inner],  # noqa: S607
        check=False,
        capture_output=True,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
    )

    assert result.returncode == 7
    assert out.read_text() == "complete-old\n"
    assert log.read_text() == "complete-old-log\n"
    assert not list(tmp_path.glob(".H.-sapiens.partial.*"))


def test_refinenovo_runner_isolates_concurrent_append_files(tmp_path):
    env_root = tmp_path / "envs" / "ctc"
    source_dir = env_root / "denovo" / "RefineNovo"
    source_dir.mkdir(parents=True)
    (source_dir / "refineNovo_massivekb.ckpt").touch()
    (tmp_path / "refinenovo_to_csv.py").touch()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_python = bin_dir / "python"
    fake_python.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == -B && "$2" == -m && "$3" == experiments.benchmark.refinenovo_native && "$4" == run && "$5" == -- ]]; then
  for arg in "$@"; do
    [[ "$arg" == --output=* ]] && out="${arg#--output=}"
  done
  printf '%s\n' "$PWD" > "$out.workdir"
  sleep 0.2
  printf 'label: %s prediction: PEPTIDE charge: 2 score: 0.9\n' "$(basename "$out")" > denovo_LAUD.txt
else
  cp "$2" "$3"
fi
"""
    )
    fake_python.chmod(0o755)
    fake_module = bin_dir / "module"
    fake_module.write_text("#!/usr/bin/env bash\nexit 0\n")
    fake_module.chmod(0o755)

    runner = Path("experiments/benchmark/model_runners/refinenovo/run.sh").resolve()
    common_env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PIXI_PROJECT_ROOT": str(env_root),
        "TMPDIR": str(tmp_path / "work"),
    }
    outputs = [tmp_path / "first.csv", tmp_path / "second.csv"]
    processes = [
        subprocess.Popen(  # noqa: S603
            [str(runner), str(tmp_path / f"source-{index}.mgf"), str(output), "refineNovo_massivekb.ckpt"],
            env=common_env,
        )
        for index, output in enumerate(outputs)
    ]
    assert [process.wait() for process in processes] == [0, 0]

    workdirs = [(output.parent / f"{output.name}.workdir").read_text().strip() for output in outputs]
    assert len(set(workdirs)) == 2
    assert outputs[0].read_text().startswith("label: first.csv ")
    assert outputs[1].read_text().startswith("label: second.csv ")


def test_refinenovo_runner_applies_explicit_prediction_batch_size(tmp_path):
    env_root = tmp_path / "envs" / "ctc"
    source_dir = env_root / "denovo" / "RefineNovo"
    (source_dir / "RefineNovo").mkdir(parents=True)
    (source_dir / "RefineNovo" / "config.yaml").write_text("predict_batch_size: 64\n")
    (source_dir / "refineNovo_massivekb.ckpt").touch()
    (tmp_path / "refinenovo_to_csv.py").touch()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(
        bin_dir / "python",
        """if [[ "$1" == -B && "$2" == -m && "$3" == experiments.benchmark.refinenovo_native && "$4" == run && "$5" == -- ]]; then
  for arg in "$@"; do
    if [[ "$arg" == --config=* ]]; then
      grep '^predict_batch_size:' "${arg#--config=}" > "$CONFIG_CAPTURE"
    fi
  done
  printf 'label: probe prediction: PEPTIDE charge: 2 score: 0.9\n' > denovo_LAUD.txt
else
  cp "$2" "$3"
fi
""",
    )
    _write_executable(bin_dir / "module", "exit 0\n")

    output = tmp_path / "prediction.csv"
    result = subprocess.run(  # noqa: S603
        [
            str(Path("experiments/benchmark/model_runners/refinenovo/run.sh").resolve()),
            str(tmp_path / "source.mgf"),
            str(output),
            "refineNovo_massivekb.ckpt",
        ],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "PIXI_PROJECT_ROOT": str(env_root),
            "TMPDIR": str(tmp_path / "work"),
            "REFINENOVO_PREDICT_BATCH_SIZE": "16",
            "CONFIG_CAPTURE": str(tmp_path / "active-config.txt"),
        },
        check=False,
    )

    assert result.returncode == 0
    assert (tmp_path / "active-config.txt").read_text() == "predict_batch_size: 16\n"


def test_piprimenovo_runner_isolates_concurrent_fixed_outputs(tmp_path):
    env_root = tmp_path / "envs" / "ctc"
    source = tmp_path / "author-source"
    (source / "PrimeNovo").mkdir(parents=True)
    original_config = source / "PrimeNovo" / "config.yaml"
    original_config.write_text("n_beams: 5  # No beam search\n")
    env_root.mkdir(parents=True)
    (env_root / "pi-PrimeNovo").symlink_to(source, target_is_directory=True)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_python = bin_dir / "python"
    fake_python.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$PWD" > "$EXPECTED_OUTPUT.workdir"
cp "${PYTHONPATH%%:*}/PrimeNovo/config.yaml" "$EXPECTED_OUTPUT.config"
sleep 0.2
printf '%s\n' "$EXPECTED_OUTPUT" > denovo.tsv
"""
    )
    fake_python.chmod(0o755)

    runner = Path("experiments/benchmark/model_runners/piprimenovo/run.sh").resolve()
    common_env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PIXI_PROJECT_ROOT": str(env_root),
        "TMPDIR": str(tmp_path / "work"),
    }
    outputs = [tmp_path / "first.tsv", tmp_path / "second.tsv"]
    processes = [
        subprocess.Popen(  # noqa: S603
            [str(runner), str(tmp_path / f"source-{index}.mgf"), str(output), str(tmp_path / "model.ckpt")],
            env={**common_env, "EXPECTED_OUTPUT": str(output)},
        )
        for index, output in enumerate(outputs)
    ]
    assert [process.wait() for process in processes] == [0, 0]

    workdirs = [(output.parent / f"{output.name}.workdir").read_text().strip() for output in outputs]
    assert len(set(workdirs)) == 2
    assert [output.read_text().strip() for output in outputs] == [str(output) for output in outputs]
    assert original_config.read_text() == "n_beams: 5  # No beam search\n"
    assert [int(output.with_suffix(".tsv.config").read_text().split(":", 1)[1].split()[0]) for output in outputs] == [
        40,
        40,
    ]


def test_piprimenovo_runner_keeps_existing_output_when_publication_fails(tmp_path):
    env_root = tmp_path / "envs" / "ctc"
    (env_root / "pi-PrimeNovo" / "PrimeNovo").mkdir(parents=True)
    (env_root / "pi-PrimeNovo" / "PrimeNovo" / "config.yaml").write_text("n_beams: 5  # No beam search\n")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_python = bin_dir / "python"
    fake_python.write_text("#!/usr/bin/env bash\nprintf 'new\\n' > denovo.tsv\n")
    fake_python.chmod(0o755)
    fake_copy = bin_dir / "cp"
    fake_copy.write_text("#!/usr/bin/env bash\nprintf 'partial\\n' > \"$2\"\nexit 1\n")
    fake_copy.chmod(0o755)

    output = tmp_path / "prediction.tsv"
    output.write_text("complete-old\n")
    runner = Path("experiments/benchmark/model_runners/piprimenovo/run.sh").resolve()
    result = subprocess.run(  # noqa: S603
        [str(runner), str(tmp_path / "source.mgf"), str(output), str(tmp_path / "model.ckpt")],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "PIXI_PROJECT_ROOT": str(env_root),
            "TMPDIR": str(tmp_path / "work"),
        },
        check=False,
    )

    assert result.returncode != 0
    assert output.read_text() == "complete-old\n"
    assert not list(tmp_path.glob(".prediction.tsv.partial.*"))


def test_refinenovo_runner_keeps_existing_output_when_conversion_fails(tmp_path):
    env_root = tmp_path / "envs" / "ctc"
    source_dir = env_root / "denovo" / "RefineNovo"
    source_dir.mkdir(parents=True)
    (source_dir / "refineNovo_massivekb.ckpt").touch()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_python = bin_dir / "python"
    fake_python.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == -B && "$2" == -m && "$3" == experiments.benchmark.refinenovo_native && "$4" == run && "$5" == -- ]]; then
  printf 'complete model output\n' > denovo_LAUD.txt
else
  printf 'partial conversion\n' > "$3"
  exit 1
fi
"""
    )
    fake_python.chmod(0o755)
    fake_module = bin_dir / "module"
    fake_module.write_text("#!/usr/bin/env bash\nexit 0\n")
    fake_module.chmod(0o755)

    output = tmp_path / "prediction.csv"
    output.write_text("complete-old\n")
    runner = Path("experiments/benchmark/model_runners/refinenovo/run.sh").resolve()
    result = subprocess.run(  # noqa: S603
        [str(runner), str(tmp_path / "source.mgf"), str(output), "refineNovo_massivekb.ckpt"],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "PIXI_PROJECT_ROOT": str(env_root),
            "TMPDIR": str(tmp_path / "work"),
        },
        check=False,
    )

    assert result.returncode != 0
    assert output.read_text() == "complete-old\n"
    assert not list(tmp_path.glob(".prediction.csv.partial.*"))


@pytest.mark.parametrize("model", ["instanovo", "instanovo-plus"])
def test_instanovo_runner_skips_only_valid_complete_output(tmp_path, model):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_instanovo_python(bin_dir / "python")
    mgf = tmp_path / "source.mgf"
    mgf.write_text("BEGIN IONS\nEND IONS\n" * 2)
    output = tmp_path / "prediction.csv"
    complete = "prediction\nOLD_A\nOLD_B\n"
    output.write_text(complete)
    args_log = tmp_path / "args.txt"

    subprocess.run(  # noqa: S603
        [
            str(Path(f"experiments/benchmark/model_runners/{model}/run.sh").resolve()),
            str(mgf),
            str(output),
            str(tmp_path / "model.ckpt"),
            *([str(tmp_path / "base.ckpt")] if model == "instanovo-plus" else []),
        ],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "ARGS_LOG": str(args_log),
            "REAL_PYTHON": sys.executable,
            "PREDICTION_EXIT_CODE": "9",
        },
        check=True,
    )

    assert output.read_text() == complete
    assert not args_log.exists()
    assert not list(tmp_path.glob("prediction.csv.invalid.*"))


@pytest.mark.parametrize("model", ["instanovo", "instanovo-plus"])
def test_instanovo_runner_quarantines_truncated_output_then_atomically_replaces_it(tmp_path, model):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_instanovo_python(bin_dir / "python")
    mgf = tmp_path / "source.mgf"
    mgf.write_text("BEGIN IONS\nEND IONS\n" * 2)
    output = tmp_path / "prediction.csv"
    truncated = "prediction\nOLD_ONLY\n"
    output.write_text(truncated)

    subprocess.run(  # noqa: S603
        [
            str(Path(f"experiments/benchmark/model_runners/{model}/run.sh").resolve()),
            str(mgf),
            str(output),
            str(tmp_path / "model.ckpt"),
            *([str(tmp_path / "base.ckpt")] if model == "instanovo-plus" else []),
        ],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "ARGS_LOG": str(tmp_path / "args.txt"),
            "REAL_PYTHON": sys.executable,
            "PREDICTION_ROWS": "2",
        },
        check=True,
    )

    assert output.read_text() == "prediction\nPEPTIDE\nPEPTIDE\n"
    quarantined = list(tmp_path.glob("prediction.csv.invalid.*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text() == truncated
    assert not list(tmp_path.glob(".prediction.csv.partial.*"))


@pytest.mark.parametrize("model", ["instanovo", "instanovo-plus"])
def test_instanovo_runner_propagates_child_failure_and_quarantines_nonempty_partial(tmp_path, model):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_instanovo_python(bin_dir / "python")
    mgf = tmp_path / "source.mgf"
    mgf.write_text("BEGIN IONS\nEND IONS\n")
    output = tmp_path / "prediction.csv"

    result = subprocess.run(  # noqa: S603
        [
            str(Path(f"experiments/benchmark/model_runners/{model}/run.sh").resolve()),
            str(mgf),
            str(output),
            str(tmp_path / "model.ckpt"),
            *([str(tmp_path / "base.ckpt")] if model == "instanovo-plus" else []),
        ],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "ARGS_LOG": str(tmp_path / "args.txt"),
            "REAL_PYTHON": sys.executable,
            "PREDICTION_ROWS": "1",
            "PREDICTION_EXIT_CODE": "7",
        },
        check=False,
    )

    assert result.returncode == 7
    assert not output.exists()
    quarantined = list(tmp_path.glob(".prediction.csv.partial.*.invalid.*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text() == "prediction\nPEPTIDE\n"
