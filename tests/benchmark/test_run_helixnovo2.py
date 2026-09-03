import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.benchmark import run_helixnovo2
from experiments.benchmark.registry import ModelSpec


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path, Path, Path]:
    source = tmp_path / "runtime" / "source"
    source.mkdir(parents=True)
    (source / "main.py").write_text("")
    config = source / "config.yaml"
    config.write_text("decoding: greedy\nn_workers: 0\n")
    checkpoint = source.parent / "safe.ckpt"
    checkpoint.touch()
    mgf = tmp_path / "sample.mgf"
    mgf.write_text("BEGIN IONS\nTITLE=scan=1\nEND IONS\n")
    output = tmp_path / "predictions" / "sample.csv"
    temp_dir = tmp_path / "job-tmp"
    runtime_python = Path(sys.executable)
    return source, checkpoint, config, mgf, output, temp_dir, runtime_python


def test_runner_sandboxes_native_inference_then_converts(monkeypatch, tmp_path: Path) -> None:
    source, checkpoint, config, mgf, output, temp_dir, runtime_python = _inputs(tmp_path)
    sandbox_probe = tmp_path / "sandbox-probe"
    sandbox_probe.write_text("launcher-token")
    monkeypatch.setenv("ALPHANOVO_FILESYSTEM_SANDBOXED", "launcher-token")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setattr(run_helixnovo2, "close_inherited_fds", lambda: None)
    monkeypatch.setattr(run_helixnovo2, "install_network_filter", lambda: None)
    monkeypatch.setattr(run_helixnovo2, "assert_network_denied", lambda: None)
    monkeypatch.setattr(
        run_helixnovo2,
        "_validate_sandbox_attestation",
        lambda path, _token: path,
        raising=False,
    )
    monkeypatch.setattr(
        run_helixnovo2,
        "assert_filesystem_restricted",
        lambda _writable, _sandbox_probe: None,
    )

    def fake_run(command, **kwargs):
        assert command == [
            str(runtime_python.resolve()),
            "main.py",
            "--mode=denovo",
            f"--config={config.resolve()}",
            "--gpu=0",
            f"--output={output.resolve()}",
            f"--peak_path={mgf.resolve()}",
            f"--model={checkpoint.resolve()}",
        ]
        assert kwargs["cwd"] == source.resolve()
        assert kwargs["check"] is True
        assert kwargs["stdin"] is subprocess.DEVNULL
        assert "AWS_SECRET_ACCESS_KEY" not in kwargs["env"]
        assert kwargs["env"]["PYTHONWARNINGS"] == "ignore"
        Path(f"{output.resolve().with_suffix('')}_denovo.txt").write_text(
            "scan=1\tF1\t0.1\tR1\t0.2\tF2\t0.3\tR2\t0.4\tFINAL\t0.9\n"
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run_helixnovo2.subprocess, "run", fake_run)

    assert (
        run_helixnovo2.run(
            source,
            checkpoint,
            config,
            mgf,
            output,
            temp_dir,
            runtime_python,
            sandbox_probe=sandbox_probe,
        )
        == 1
    )
    with output.open(newline="") as handle:
        assert list(csv.DictReader(handle)) == [{"title": "scan=1", "prediction": "FINAL", "score": "0.9"}]


def test_runner_reexecs_through_filesystem_sandbox_with_launcher_attestation(
    monkeypatch,
    tmp_path: Path,
) -> None:
    source, checkpoint, config, mgf, output, temp_dir, runtime_python = _inputs(tmp_path)
    monkeypatch.delenv("ALPHANOVO_FILESYSTEM_SANDBOXED", raising=False)
    observed: dict[str, object] = {}

    def fake_filesystem_sandbox(command, writable, readonly):
        observed["command"] = command
        observed["writable"] = writable
        observed["readonly"] = readonly
        sandbox_probe = readonly[-1]
        observed["sandbox_probe"] = sandbox_probe
        assert sandbox_probe.parent == run_helixnovo2._SANDBOX_PROBE_DIRECTORY
        assert sandbox_probe.is_file()
        assert os.access(sandbox_probe, os.W_OK)
        return ["/usr/bin/setpriv", "--no-new-privs", "--", *command]

    def fake_exec(file, argv, env):
        observed["file"] = file
        observed["argv"] = argv
        observed["env"] = env
        assert (
            run_helixnovo2._validate_sandbox_attestation(
                observed["sandbox_probe"],
                env["ALPHANOVO_FILESYSTEM_SANDBOXED"],
            )
            == observed["sandbox_probe"]
        )
        raise RuntimeError("reexec captured")

    monkeypatch.setattr(run_helixnovo2, "filesystem_reexec_argv", fake_filesystem_sandbox)
    monkeypatch.setattr(run_helixnovo2.os, "execvpe", fake_exec)

    with pytest.raises(RuntimeError, match="reexec captured"):
        run_helixnovo2.run(
            source,
            checkpoint,
            config,
            mgf,
            output,
            temp_dir,
            runtime_python,
        )

    assert observed["file"] == "/usr/bin/setpriv"
    attestation = observed["env"]["ALPHANOVO_FILESYSTEM_SANDBOXED"]
    assert isinstance(attestation, str)
    assert len(attestation) >= 32
    assert observed["writable"] == [output.parent.resolve(), temp_dir.resolve()]
    assert set(observed["readonly"][:-1]) == {
        source.resolve(),
        checkpoint.resolve(),
        config.resolve(),
        mgf.resolve(),
        runtime_python.resolve(),
        Path(run_helixnovo2.__file__).resolve(),
        Path(run_helixnovo2.__file__).resolve().parents[2],
        Path(sys.executable).resolve(),
    }
    assert not observed["sandbox_probe"].exists()
    assert observed["command"][:3] == [
        sys.executable,
        "-m",
        "experiments.benchmark.run_helixnovo2",
    ]
    probe_option = observed["command"].index("--sandbox-probe")
    assert observed["command"][probe_option + 1] == str(observed["sandbox_probe"])


def test_runner_can_explicitly_skip_process_sandboxes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, checkpoint, config, mgf, output, temp_dir, runtime_python = _inputs(tmp_path)
    calls: list[str] = []
    monkeypatch.delenv("ALPHANOVO_FILESYSTEM_SANDBOXED", raising=False)
    monkeypatch.setattr(
        run_helixnovo2,
        "filesystem_reexec_argv",
        lambda *_args, **_kwargs: pytest.fail("filesystem sandbox must not be invoked"),
    )
    monkeypatch.setattr(
        run_helixnovo2,
        "assert_filesystem_restricted",
        lambda *_args, **_kwargs: pytest.fail("filesystem assertion must not be invoked"),
    )
    monkeypatch.setattr(run_helixnovo2, "close_inherited_fds", lambda: calls.append("close_fds"))
    monkeypatch.setattr(run_helixnovo2, "install_network_filter", lambda: calls.append("network_filter"))
    monkeypatch.setattr(run_helixnovo2, "assert_network_denied", lambda: calls.append("network_assertion"))

    def fake_run(command, **kwargs):
        Path(f"{output.resolve().with_suffix('')}_denovo.txt").write_text(
            "scan=1\tF1\t0.1\tR1\t0.2\tF2\t0.3\tR2\t0.4\tFINAL\t0.9\n"
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run_helixnovo2.subprocess, "run", fake_run)

    assert (
        run_helixnovo2.run(
            source,
            checkpoint,
            config,
            mgf,
            output,
            temp_dir,
            runtime_python,
            filesystem_sandbox=False,
            network_sandbox=False,
        )
        == 1
    )
    assert calls == ["close_fds"]


def test_runner_rejects_preset_sandbox_marker_without_launcher_attestation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, checkpoint, config, mgf, output, temp_dir, runtime_python = _inputs(tmp_path)
    monkeypatch.setenv("ALPHANOVO_FILESYSTEM_SANDBOXED", "forged")

    with pytest.raises(RuntimeError, match="launcher attestation"):
        run_helixnovo2.run(
            source,
            checkpoint,
            config,
            mgf,
            output,
            temp_dir,
            runtime_python,
        )

    assert not output.parent.exists()
    assert not temp_dir.exists()


def test_sandbox_attestation_rejects_wrong_token(tmp_path: Path) -> None:
    writable = tmp_path / "writable"
    writable.mkdir()
    sandbox_probe, _token = run_helixnovo2._create_sandbox_attestation([writable])
    try:
        with pytest.raises(RuntimeError, match="attestation token"):
            run_helixnovo2._validate_sandbox_attestation(sandbox_probe, "0" * 64)
    finally:
        sandbox_probe.unlink(missing_ok=True)


@pytest.mark.parametrize(
    ("config_text", "message"),
    [
        ("decoding: beam search\nn_workers: 0\n", "greedy"),
        ("decoding: greedy\nn_workers: 2\n", "n_workers"),
    ],
)
def test_runner_rejects_unsafe_model_config(tmp_path: Path, config_text: str, message: str) -> None:
    source, checkpoint, config, mgf, output, temp_dir, runtime_python = _inputs(tmp_path)
    config.write_text(config_text)

    with pytest.raises(ValueError, match=message):
        run_helixnovo2.run(
            source,
            checkpoint,
            config,
            mgf,
            output,
            temp_dir,
            runtime_python,
        )


def test_runner_refuses_stale_rank_output(monkeypatch, tmp_path: Path) -> None:
    source, checkpoint, config, mgf, output, temp_dir, runtime_python = _inputs(tmp_path)
    output.parent.mkdir(parents=True)
    stale_rank = Path(f"{output.with_suffix('')}_0_denovo.txt")
    stale_rank.write_text("stale\n")
    monkeypatch.delenv("ALPHANOVO_FILESYSTEM_SANDBOXED", raising=False)
    monkeypatch.setattr(
        run_helixnovo2.os,
        "execvpe",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not re-exec")),
    )

    with pytest.raises(FileExistsError, match="stale output"):
        run_helixnovo2.run(
            source,
            checkpoint,
            config,
            mgf,
            output,
            temp_dir,
            runtime_python,
        )


def _pihelixnovo2_model() -> ModelSpec:
    return ModelSpec(
        name="PiHelixNovo2",
        kind="competitor",
        tier=2,
        output_format="csv",
        score_sub="pihelixnovo",
        env="helixnovo",
        checkpoint="safe.ckpt",
        run_cmd="runner {mgf} {out} {ckpt}",
        pixi_as_is=True,
    )


def test_reinference_failure_preserves_existing_output_and_cleans_native_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mgf = tmp_path / "sample.mgf"
    mgf.write_text("BEGIN IONS\nEND IONS\n")
    output = tmp_path / "predictions" / "sample.csv"
    output.parent.mkdir()
    output.write_text("title,prediction,score\nold,OLD,0.1\n")
    temporary_parent: Path | None = None

    def fake_build(_model, _mgf, temporary_output):
        nonlocal temporary_parent
        temporary_parent = temporary_output.parent
        temporary_output.write_text("title,prediction,score\nnew,NEW,0.9\n")
        temporary_output.with_suffix("").with_name(f"{temporary_output.stem}_denovo").with_suffix(".txt").write_text(
            "native"
        )
        temporary_output.with_suffix(".log").write_text("log")
        temporary_output.with_suffix("").with_name(f"{temporary_output.stem}_0_denovo").with_suffix(".txt").write_text(
            "rank"
        )
        return ["runner"]

    monkeypatch.setattr(run_helixnovo2, "build_run_command", fake_build)
    monkeypatch.setattr(
        run_helixnovo2.subprocess,
        "run",
        lambda command, **_kwargs: (_ for _ in ()).throw(subprocess.CalledProcessError(17, command)),
    )

    with pytest.raises(subprocess.CalledProcessError) as error:
        run_helixnovo2.rerun_and_replace(_pihelixnovo2_model(), mgf, output, 1)

    assert error.value.returncode == 17
    assert output.read_text() == "title,prediction,score\nold,OLD,0.1\n"
    assert temporary_parent is not None
    assert not temporary_parent.exists()


def test_reinference_cardinality_failure_preserves_existing_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mgf = tmp_path / "sample.mgf"
    mgf.write_text("BEGIN IONS\nEND IONS\nBEGIN IONS\nEND IONS\n")
    output = tmp_path / "predictions" / "sample.csv"
    output.parent.mkdir()
    output.write_text("title,prediction,score\nold,OLD,0.1\n")
    temporary_parent: Path | None = None

    def fake_build(_model, _mgf, temporary_output):
        nonlocal temporary_parent
        temporary_parent = temporary_output.parent
        temporary_output.write_text("title,prediction,score\nnew,NEW,0.9\n")
        return ["runner"]

    monkeypatch.setattr(run_helixnovo2, "build_run_command", fake_build)
    monkeypatch.setattr(
        run_helixnovo2.subprocess,
        "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(command, 0),
    )

    with pytest.raises(ValueError, match="expected 2, observed 1"):
        run_helixnovo2.rerun_and_replace(_pihelixnovo2_model(), mgf, output, 2)

    assert output.read_text() == "title,prediction,score\nold,OLD,0.1\n"
    assert temporary_parent is not None
    assert not temporary_parent.exists()


def test_filesystem_self_test_detects_mutable_launcher_probe(tmp_path: Path) -> None:
    sandbox_probe = tmp_path / "sandbox-probe"
    writable = [tmp_path / "output", tmp_path / "temp"]
    sandbox_probe.write_text("launcher-token")
    for path in writable:
        path.mkdir()

    with pytest.raises(RuntimeError, match="filesystem self-test failed"):
        run_helixnovo2.assert_filesystem_restricted(writable, sandbox_probe)

    assert all(list(path.iterdir()) == [] for path in writable)
    assert sandbox_probe.read_text().startswith("launcher-token")
