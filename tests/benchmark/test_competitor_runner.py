import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.benchmark.instanovo_output import _validate as _validate_instanovo_output
from experiments.benchmark.models.competitor_runner import (
    MANIFEST,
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


def test_long_competitor_array_respects_four_gpu_user_cap():
    script = Path("experiments/benchmark/per_species_competitor.sbatch").read_text()

    assert "#SBATCH --time=48:00:00" in script
    assert "#SBATCH --array=0-55%4" in script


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


def test_one_command_per_mgf(tmp_path):
    mgf = tmp_path / "mgf"
    mgf.mkdir()
    (mgf / "human.mgf").touch()
    (mgf / "yeast.mgf").touch()
    cell = DatasetCell("c", "nine", None, mgf)
    model = ModelSpec(
        "Casanovo",
        "competitor",
        1,
        "mztab",
        "casanovo",
        "casanovo",
        "ck.ckpt",
        run_cmd="casanovo sequence -o {out} --model {ckpt} {mgf}",
    )
    cmds = build_run_commands(model, cell, tmp_path / "preds")
    assert len(cmds) == 2
    # Benchmark environments are built once by setup.sh and are read-only at run time.
    assert cmds[0][:4] == ["pixi", "run", "--frozen", "--no-install"]
    # One shared workspace; the env is selected by name, not by manifest path.
    assert cmds[0][4:8] == ["--manifest-path", str(MANIFEST), "--environment", "casanovo"]
    assert cmds[0][8:10] == ["bash", "-lc"]
    joined = " ".join(cmds[0])
    assert "casanovo sequence" in joined
    assert "human.mgf" in joined
    assert output_ext(model) == "mztab"


def test_build_run_command_targets_one_exact_mgf(tmp_path):
    mgf = tmp_path / "human.mgf"
    mgf.touch()
    model = ModelSpec(
        "PiHelixNovo2",
        "competitor",
        2,
        "csv",
        "instanovo",
        "adanovo",
        "safe.ckpt",
        run_cmd="python -m runner {mgf} {out} {ckpt}",
        pixi_as_is=True,
    )

    command = build_run_command(model, mgf, tmp_path / "human.csv")

    assert command[:11] == [
        "pixi",
        "run",
        "--frozen",
        "--no-install",
        "--as-is",
        "--manifest-path",
        str(MANIFEST),
        "--environment",
        "adanovo",
        "bash",
        "-lc",
    ]
    joined = " ".join(command)
    assert str(mgf) in joined
    assert str(tmp_path / "human.csv") in joined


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


def test_as_is_model_never_installs_or_updates_environment(tmp_path):
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "human.mgf").touch()
    model = ModelSpec(
        "PiHelixNovo2",
        "competitor",
        2,
        "csv",
        "instanovo",
        "helixnovo",
        "safe.ckpt",
        prediction_column="prediction",
        run_cmd="python -m runner {mgf} {out} {ckpt}",
        pixi_as_is=True,
    )

    command = build_run_commands(
        model,
        DatasetCell("c", "five", None, mgf_dir),
        tmp_path / "pred",
    )[0]

    # --frozen --no-install is the part that makes the name true: without them `pixi run` re-resolves
    # PyPI whenever its cache is cold, which is every fresh compute node, and these environments are
    # only partly pixi-managed because setup.sh pip-installs each tool's upstream requirements.txt.
    # That is what half-replaced the ctc environment's pinned numpy==1.23.5 with numpy 2.2.6.
    assert command[:5] == ["pixi", "run", "--frozen", "--no-install", "--as-is"]
    assert command[5:9] == ["--manifest-path", str(MANIFEST), "--environment", "helixnovo"]


def test_every_registry_run_cmd_survives_formatting(tmp_path):
    """Guard the str.format collision: a bare ``${var%.ext}`` in a run_cmd reads as a
    format field and raises KeyError, so every registered run_cmd must interpolate."""
    for model in load_models(Path("experiments/benchmark/config/models.yaml")).values():
        if not model.run_cmd:
            continue
        cmd = build_run_command(model, tmp_path / "s.mgf", tmp_path / f"s.{output_ext(model)}")
        assert "{out}" not in " ".join(cmd)
        assert "{mgf}" not in " ".join(cmd)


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
        ["bash", "-lc", inner],  # noqa: S607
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
if [[ "$1" == "-m" ]]; then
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
        """if [[ "$1" == "-m" ]]; then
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
    # The runner stages a private clone and rewrites `n_beams` in this config, so a source tree
    # without it is not a valid pi-PrimeNovo checkout and the runner refuses it.
    (env_root / "pi-PrimeNovo" / "PrimeNovo").mkdir(parents=True)
    (env_root / "pi-PrimeNovo" / "PrimeNovo" / "config.yaml").write_text("n_beams: 5  # No beam search\n")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_python = bin_dir / "python"
    fake_python.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$PWD" > "$EXPECTED_OUTPUT.workdir"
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
if [[ "$1" == "-m" ]]; then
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


@pytest.mark.parametrize("model", ["casanovo", "instanovo", "instanovo-plus", "modanovo"])
def test_direct_cli_runners_forward_author_arguments(tmp_path, model):
    binary = "python" if model in {"instanovo", "instanovo-plus"} else model
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_log = tmp_path / "args.txt"
    if model in {"instanovo", "instanovo-plus"}:
        _write_instanovo_python(bin_dir / binary)
    else:
        stub_body = """printf 'weights=%s\n' "${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-}" > "$ARGS_LOG"\n"""
        stub_body += """printf '%s\n' "$@" >> "$ARGS_LOG"\n"""
        if model == "casanovo":
            stub_body += """
while [[ $# -gt 0 ]]; do
  case "$1" in
    -d) out_dir=$2; shift 2 ;;
    -o) out_root=$2; shift 2 ;;
    *) shift ;;
  esac
done
printf 'complete-new\n' > "$out_dir/$out_root.mztab"
printf 'complete-new-log\n' > "$out_dir/$out_root.log"
"""
        _write_executable(bin_dir / binary, stub_body)
    mgf = tmp_path / "source.mgf"
    checkpoint = tmp_path / "model.ckpt"
    mgf.write_text("BEGIN IONS\nEND IONS\n")
    checkpoint.touch()
    extension = "mztab" if model in {"casanovo", "modanovo"} else "csv"
    output = tmp_path / "out" / f"prediction.{extension}"
    if model == "casanovo":
        output.parent.mkdir(parents=True)
        output.write_text("complete-old\n")
        output.with_suffix(".log").write_text("complete-old-log\n")
    runner = Path(f"experiments/benchmark/model_runners/{model}/run.sh").resolve()

    subprocess.run(  # noqa: S603
        [str(runner), str(mgf), str(output), str(checkpoint)],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "ARGS_LOG": str(args_log),
            "REAL_PYTHON": sys.executable,
            "PREDICTION_ROWS": "1",
        },
        check=True,
    )

    lines = args_log.read_text().splitlines()
    if model == "casanovo":
        assert lines[:4] == ["weights=", "sequence", "-d", str(output.parent)]
        assert lines[4] == "-o"
        assert lines[5].startswith(".prediction.partial.")
        assert lines[6:8] == ["--model", str(checkpoint)]
        assert lines[8] == "--config"
        assert Path(lines[9]).resolve() == Path("experiments/benchmark/envs/casanovo/sequence.yaml").resolve()
        assert lines[10] == str(mgf)
        assert output.read_text() == "complete-new\n"
        assert output.with_suffix(".log").read_text() == "complete-new-log\n"
        assert not list(output.parent.glob(".prediction.partial.*"))
        return
    if model == "instanovo":
        expected = [
            "weights=",
            "seed=101",
            "-m",
            "experiments.benchmark.instanovo_seeded",
            "predict",
            "--data-path",
            str(mgf),
            "--output-path",
            lines[8],
            "--instanovo-model",
            str(checkpoint),
            "--no-refinement",
            "use_knapsack=true",
        ]
    elif model == "instanovo-plus":
        expected = [
            "weights=",
            "seed=101",
            "-m",
            "experiments.benchmark.instanovo_seeded",
            "predict",
            "--data-path",
            str(mgf),
            "--output-path",
            lines[8],
            "--instanovo-model",
            (
                "/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/"
                "models/instanovo/instanovo-v1.2.0.ckpt"
            ),
            "--instanovo-plus-model",
            str(checkpoint),
            "--with-refinement",
            "use_knapsack=true",
        ]
    else:
        expected = [
            "weights=1",
            "sequence",
            "-o",
            str(output),
            "--model",
            str(checkpoint),
            str(mgf),
        ]
    if model in {"instanovo", "instanovo-plus"}:
        partial = Path(lines[8])
        assert partial.parent == output.parent
        assert partial.name.startswith(".prediction.csv.partial.")
        assert output.read_text() == "prediction\nPEPTIDE\n"
        assert not list(output.parent.glob(".prediction.csv.partial.*"))
    assert lines == expected


def test_instanovo_plus_runner_forwards_explicit_prediction_batch_size(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_log = tmp_path / "args.txt"
    _write_instanovo_python(bin_dir / "python")
    (tmp_path / "source.mgf").touch()

    subprocess.run(  # noqa: S603
        [
            str(Path("experiments/benchmark/model_runners/instanovo-plus/run.sh").resolve()),
            str(tmp_path / "source.mgf"),
            str(tmp_path / "prediction.csv"),
            str(tmp_path / "plus.ckpt"),
        ],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "ARGS_LOG": str(args_log),
            "INSTANOVO_PREDICT_BATCH_SIZE": "32",
            "REAL_PYTHON": sys.executable,
        },
        check=True,
    )

    assert args_log.read_text().splitlines()[-2:] == ["use_knapsack=true", "batch_size=32"]


@pytest.mark.parametrize("model", ["instanovo", "instanovo-plus"])
def test_instanovo_runners_forward_explicit_knapsack_path(tmp_path, model):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_log = tmp_path / "args.txt"
    _write_instanovo_python(bin_dir / "python")
    (tmp_path / "source.mgf").touch()
    knapsack_path = tmp_path / "knapsack"

    subprocess.run(  # noqa: S603
        [
            str(Path(f"experiments/benchmark/model_runners/{model}/run.sh").resolve()),
            str(tmp_path / "source.mgf"),
            str(tmp_path / "prediction.csv"),
            str(tmp_path / "model.ckpt"),
        ],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "ARGS_LOG": str(args_log),
            "INSTANOVO_KNAPSACK_PATH": str(knapsack_path),
            "REAL_PYTHON": sys.executable,
        },
        check=True,
    )

    assert f"knapsack_path={knapsack_path}" in args_log.read_text().splitlines()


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


def test_modanovo_runner_builds_explicit_prediction_batch_config(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    config_capture = tmp_path / "active-config.yaml"
    _write_executable(
        bin_dir / "python",
        """printf 'predict_batch_size: %s\n' "$4" > "$3"\n""",
    )
    _write_executable(
        bin_dir / "modanovo",
        """while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--config" ]]; then
    cp "$2" "$CONFIG_CAPTURE"
    exit 0
  fi
  shift
done
exit 1
""",
    )

    subprocess.run(  # noqa: S603
        [
            str(Path("experiments/benchmark/model_runners/modanovo/run.sh").resolve()),
            str(tmp_path / "source.mgf"),
            str(tmp_path / "prediction.mztab"),
            str(tmp_path / "model.ckpt"),
        ],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "MODANOVO_PREDICT_BATCH_SIZE": "256",
            "CONFIG_CAPTURE": str(config_capture),
        },
        check=True,
    )

    assert config_capture.read_text() == "predict_batch_size: 256\n"


@pytest.mark.parametrize(
    ("model", "source_directory", "expected_args"),
    [
        (
            "adanovo",
            "experiments/benchmark/envs/adanovo/adanovo_v1",
            [
                "adanovo.py",
                "--mode=denovo",
                "--model={checkpoint}",
                "--peak_path={mgf}",
                "--config=config.yaml",
                "--output={output}",
            ],
        ),
        (
            "contranovo",
            "experiments/benchmark/envs/contranovo/src",
            [
                "-m",
                "ContraNovo.ContraNovo",
                "--mode=denovo",
                "--model={checkpoint}",
                "--peak_path={mgf}",
                "--output={output}",
            ],
        ),
    ],
)
def test_in_place_python_runners_preserve_cwd_and_arguments(tmp_path, model, source_directory, expected_args):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    source_root = tmp_path / source_directory
    source_root.mkdir(parents=True)
    args_log = tmp_path / "args.txt"
    _write_executable(
        bin_dir / "python",
        """printf 'cwd=%s\n' "$PWD" > "$ARGS_LOG"
printf '%s\n' "$@" >> "$ARGS_LOG"
""",
    )
    mgf = tmp_path / "source.mgf"
    output = tmp_path / "prediction.csv"
    checkpoint = tmp_path / "model.ckpt" if model == "adanovo" else Path("ContraNovo.ckpt")
    runner = Path(f"experiments/benchmark/model_runners/{model}/run.sh").resolve()

    subprocess.run(  # noqa: S603
        [str(runner), str(mgf), str(output), str(checkpoint)],
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "ARGS_LOG": str(args_log)},
        check=True,
    )

    expected = [
        f"cwd={source_root}",
        *[arg.format(mgf=mgf, output=output, checkpoint=checkpoint) for arg in expected_args],
    ]
    assert args_log.read_text().splitlines() == expected


def test_pihelixnovo_runner_cleans_and_converts_from_source_root(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_log = tmp_path / "args.txt"
    source_root = tmp_path / "experiments" / "benchmark" / "envs" / "helixnovo" / "pi-HelixNovo"
    source_root.mkdir(parents=True)
    model_python_stub = """printf 'interpreter=model\n' >> "$ARGS_LOG"
printf 'cwd=%s\n' "$PWD" >> "$ARGS_LOG"
printf 'arg=%s\n' "$@" >> "$ARGS_LOG"
printf '%s\n' end >> "$ARGS_LOG"
"""
    _write_executable(bin_dir / "python", model_python_stub)
    mgf = tmp_path / "source.mgf"
    output = tmp_path / "prediction.csv"
    checkpoint = tmp_path / "model.ckpt"
    pixi_root = tmp_path / "experiments" / "benchmark" / "envs" / "helixnovo"
    project_python = tmp_path / ".venv" / "bin" / "python"
    project_python.parent.mkdir(parents=True)
    _write_executable(
        project_python,
        """printf 'interpreter=project\n' >> "$ARGS_LOG"
printf 'cwd=%s\n' "$PWD" >> "$ARGS_LOG"
printf 'arg=%s\n' "$@" >> "$ARGS_LOG"
printf '%s\n' end >> "$ARGS_LOG"
""",
    )
    runner = Path("experiments/benchmark/model_runners/pihelixnovo/run.sh").resolve()

    subprocess.run(  # noqa: S603
        [str(runner), str(mgf), str(output), str(checkpoint)],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "ARGS_LOG": str(args_log),
            "PIXI_PROJECT_ROOT": str(pixi_root),
        },
        check=True,
    )

    lines = args_log.read_text().splitlines()
    # The runner now opens with a compute-capability preflight, invoked as `python -` with the
    # probe on stdin. It MUST come before anything that touches the filesystem: on an sm_90 card
    # this env's torch silently returns garbage from masked indexing, and an earlier ordering let
    # a mis-placed job delete a good result before failing.
    assert lines[:3] == ["interpreter=model", f"cwd={tmp_path}", "arg=-"]
    inference = lines.index("arg=main.py")
    assert lines[inference : inference + 2] == ["arg=main.py", "arg=--mode=denovo"]
    assert inference > 3, "inference must run after the capability preflight"
    assert f"arg=--output={output}" in lines
    assert f"arg=--peak_path={mgf}" in lines
    assert f"arg=--model={checkpoint}" in lines
    assert lines[-5:] == [
        "interpreter=project",
        f"cwd={source_root}",
        f"arg={pixi_root}/../../helixnovo_to_csv.py",
        f"arg={output}",
        "end",
    ]


def test_rnova_runner_validates_runtime_before_inference(tmp_path):
    repo_root = tmp_path / "repo"
    env_root = repo_root / "experiments" / "benchmark" / "envs" / "rnova"
    env_root.mkdir(parents=True)
    args_log = tmp_path / "args.txt"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "uv", """printf 'uv=%s\n' "$*" >> "$ARGS_LOG"\n""")
    _write_executable(
        env_root / "run_isolated.sh",
        """printf 'run=%s\n' "$*" >> "$ARGS_LOG"\n""",
    )
    mgf = tmp_path / "source.mgf"
    output = tmp_path / "prediction.csv"
    runner = Path("experiments/benchmark/model_runners/rnova/run.sh").resolve()

    subprocess.run(  # noqa: S603
        [str(runner), str(mgf), str(output)],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "ARGS_LOG": str(args_log),
            "PIXI_PROJECT_ROOT": str(env_root),
        },
        check=True,
    )

    assert args_log.read_text().splitlines() == [
        (
            f"uv=run --offline --frozen --project {repo_root} python -m "
            f"experiments.benchmark.rnova_cache validate-runtime {env_root} {env_root}/runtime_manifest.json"
        ),
        f"run={mgf} {output}",
    ]
