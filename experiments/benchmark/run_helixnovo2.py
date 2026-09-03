"""Run pi-HelixNovo2 with offline process and filesystem isolation."""

from __future__ import annotations

import csv
import errno
import os
import secrets
import socket
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import typer
import yaml

from experiments.benchmark.helixnovo2_to_csv import convert_helixnovo2
from experiments.benchmark.models.competitor_runner import build_run_command
from experiments.benchmark.offline_exec import (
    close_inherited_fds,
    filesystem_reexec_argv,
    install_network_filter,
    restricted_environment,
)
from experiments.benchmark.registry import ModelSpec

app = typer.Typer(add_completion=False)
_FILESYSTEM_SANDBOX_MARKER = "ALPHANOVO_FILESYSTEM_SANDBOXED"
_SANDBOX_PROBE_DIRECTORY = Path("/tmp")  # noqa: S108
_SANDBOX_PROBE_PREFIX = ".alphanovo-filesystem-attestation-"
_TRUSTED_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _existing_file(path: Path, name: str) -> Path:
    try:
        resolved = Path(path).resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"{name} does not exist: {path}") from error
    if not resolved.is_file():
        raise ValueError(f"{name} is not a regular file: {path}")
    return resolved


def _existing_directory(path: Path, name: str) -> Path:
    try:
        resolved = Path(path).resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"{name} does not exist: {path}") from error
    if not resolved.is_dir():
        raise ValueError(f"{name} is not a directory: {path}")
    return resolved


def _validate_config(config: Path, source: Path) -> None:
    try:
        config.relative_to(source)
    except ValueError as error:
        raise ValueError("config must be inside the staged source directory") from error
    document = yaml.safe_load(config.read_text())
    if not isinstance(document, dict):
        raise ValueError("config must contain a YAML mapping")  # noqa: TRY004
    if document.get("decoding") != "greedy":
        raise ValueError("pi-HelixNovo2 config must use greedy decoding")
    if document.get("n_workers") != 0:
        raise ValueError("pi-HelixNovo2 config must set n_workers to 0")


def _count_spectra(mgf: Path) -> int:
    with mgf.open("rb") as handle:
        count = sum(line.strip() == b"BEGIN IONS" for line in handle)
    if count == 0:
        raise ValueError(f"MGF contains no spectra: {mgf}")
    return count


def _reexec_command(  # noqa: PLR0913
    source: Path,
    checkpoint: Path,
    config: Path,
    mgf: Path,
    output: Path,
    temp_dir: Path,
    runtime_python: Path,
    sandbox_probe: Path,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "experiments.benchmark.run_helixnovo2",
        "--source",
        str(source),
        "--checkpoint",
        str(checkpoint),
        "--config",
        str(config),
        "--mgf",
        str(mgf),
        "--output",
        str(output),
        "--temp-dir",
        str(temp_dir),
        "--runtime-python",
        str(runtime_python),
        "--sandbox-probe",
        str(sandbox_probe),
    ]


def _create_sandbox_attestation(writable: list[Path]) -> tuple[Path, str]:
    probe_directory = _SANDBOX_PROBE_DIRECTORY.resolve(strict=True)
    token = secrets.token_hex(32)
    descriptor, raw_path = tempfile.mkstemp(prefix=_SANDBOX_PROBE_PREFIX, dir=probe_directory)
    probe = Path(raw_path)
    try:
        os.fchmod(descriptor, 0o600)
        os.write(descriptor, token.encode())
        os.fsync(descriptor)
    except BaseException:
        os.close(descriptor)
        probe.unlink(missing_ok=True)
        raise
    os.close(descriptor)

    resolved_probe = probe.resolve(strict=True)
    if any(
        resolved_probe == writable_path or resolved_probe.is_relative_to(writable_path) for writable_path in writable
    ):
        resolved_probe.unlink()
        raise ValueError("sandbox attestation probe must be outside writable roots")
    return resolved_probe, token


def _validate_sandbox_attestation(sandbox_probe: Path, token: str) -> Path:
    if len(token) < 32:
        raise RuntimeError("invalid filesystem sandbox launcher attestation")
    probe = Path(sandbox_probe)
    if not probe.is_absolute() or probe.parent != _SANDBOX_PROBE_DIRECTORY.resolve(strict=True):
        raise RuntimeError("invalid filesystem sandbox launcher attestation path")
    if not probe.name.startswith(_SANDBOX_PROBE_PREFIX):
        raise RuntimeError("invalid filesystem sandbox launcher attestation name")
    try:
        metadata = probe.lstat()
    except OSError as error:
        raise RuntimeError("filesystem sandbox launcher attestation is missing") from error
    if (
        not stat.S_ISREG(metadata.st_mode)
        or stat.S_IMODE(metadata.st_mode) != 0o600
        or metadata.st_uid != os.geteuid()
        or metadata.st_nlink != 1
    ):
        raise RuntimeError("invalid filesystem sandbox launcher attestation metadata")
    try:
        observed_token = probe.read_text()
    except OSError as error:
        raise RuntimeError("failed to read filesystem sandbox launcher attestation") from error
    if not secrets.compare_digest(observed_token, token):
        raise RuntimeError("invalid filesystem sandbox launcher attestation token")
    return probe


def _sandbox_attestation_token(sandbox_probe: Path | None) -> str | None:
    marker_present = _FILESYSTEM_SANDBOX_MARKER in os.environ
    marker = os.environ.get(_FILESYSTEM_SANDBOX_MARKER)
    probe_present = sandbox_probe is not None
    if marker_present != probe_present or (marker_present and not marker):
        raise RuntimeError("filesystem sandbox requires a launcher attestation")
    return marker


def _trusted_readonly_paths(
    source: Path,
    checkpoint: Path,
    config: Path,
    mgf: Path,
    runtime_python: Path,
) -> list[Path]:
    return [
        source,
        checkpoint,
        config,
        mgf,
        runtime_python,
        Path(__file__).resolve(),
        _TRUSTED_REPOSITORY_ROOT,
        Path(sys.executable).resolve(strict=True),
    ]


def assert_network_denied() -> None:
    """Require the installed seccomp filter to deny socket creation.

    Raises
    ------
    RuntimeError
        If socket creation is not denied with ``EPERM``.
    """
    try:
        socket.socket()
    except PermissionError as error:
        if error.errno == errno.EPERM:
            return
        raise RuntimeError(f"network self-test failed with errno {error.errno}") from error
    raise RuntimeError("network self-test failed: socket creation was permitted")


def assert_filesystem_restricted(writable: list[Path], sandbox_probe: Path) -> None:
    """Require declared writes to work and undeclared writes to fail.

    Parameters
    ----------
    writable : list[pathlib.Path]
        Directories explicitly granted write access by the filesystem sandbox.
    sandbox_probe : pathlib.Path
        Launcher-created host-writable file that must be immutable after the
        filesystem sandbox is entered.

    Raises
    ------
    RuntimeError
        If the writable probe fails or the forbidden probe succeeds.
    """
    for writable_path in writable:
        writable_probe = writable_path / f".alphanovo-writable-probe-{os.getpid()}"
        try:
            descriptor = os.open(writable_probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(descriptor)
            writable_probe.unlink()
        except OSError as error:
            raise RuntimeError(f"filesystem self-test failed in writable tree: {error}") from error

    try:
        descriptor = os.open(sandbox_probe, os.O_APPEND | os.O_WRONLY)
        try:
            os.write(descriptor, b"sandbox-bypass")
        finally:
            os.close(descriptor)
    except OSError as error:
        if error.errno in {errno.EACCES, errno.EPERM, errno.EROFS}:
            return
        raise RuntimeError(f"filesystem self-test failed with unexpected errno {error.errno}") from error
    raise RuntimeError(f"filesystem self-test failed: write was permitted at {sandbox_probe}")


def rerun_and_replace(
    model: ModelSpec,
    mgf: Path,
    output: Path,
    expected_rows: int,
) -> int:
    """Run reinference beside the destination and atomically publish it.

    Parameters
    ----------
    model : experiments.benchmark.registry.ModelSpec
        PiHelixNovo2 model specification used to construct the isolated command.
    mgf : pathlib.Path
        Input MGF passed to the model runner.
    output : pathlib.Path
        Final CSV path. An existing file remains untouched until publication.
    expected_rows : int
        Exact number of prediction rows required before publication.

    Returns
    -------
    int
        Number of rows in the published CSV.

    Raises
    ------
    subprocess.CalledProcessError
        If the isolated model command fails.
    RuntimeError
        If the command does not create a regular CSV.
    ValueError
        If the temporary CSV has the wrong row cardinality.
    """
    if model.name != "PiHelixNovo2":
        raise ValueError(f"atomic reinference is only supported for PiHelixNovo2, got {model.name}")
    if expected_rows < 0:
        raise ValueError("expected_rows must be non-negative")

    mgf = Path(mgf)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.stem}.reinference-", dir=output.parent) as temporary_dir:
        temporary_output = Path(temporary_dir) / output.name
        command = build_run_command(model, mgf, temporary_output)
        subprocess.run(command, check=True)  # noqa: S603
        if temporary_output.is_symlink() or not temporary_output.is_file():
            raise RuntimeError(f"PiHelixNovo2 reinference did not produce a regular output: {temporary_output}")
        with temporary_output.open(newline="") as handle:
            reader = csv.reader(handle)
            try:
                next(reader)
            except StopIteration as error:
                raise ValueError(f"PiHelixNovo2 reinference produced an empty CSV: {temporary_output}") from error
            observed_rows = sum(1 for _row in reader)
        if observed_rows != expected_rows:
            raise ValueError(f"prediction row mismatch for {mgf}: expected {expected_rows}, observed {observed_rows}")
        os.replace(temporary_output, output)
    return observed_rows


def run(  # noqa: C901, PLR0912, PLR0913, PLR0915
    source: Path,
    checkpoint: Path,
    config: Path,
    mgf: Path,
    output: Path,
    temp_dir: Path,
    runtime_python: Path,
    *,
    filesystem_sandbox: bool = True,
    network_sandbox: bool = True,
    sandbox_probe: Path | None = None,
) -> int:
    """Run one MGF through the sanitized pi-HelixNovo2 runtime.

    Parameters
    ----------
    source : pathlib.Path
        Staged inference-only source directory.
    checkpoint : pathlib.Path
        Safely rewritten pi-HelixNovo2 checkpoint.
    config : pathlib.Path
        Staged greedy-decoding configuration.
    mgf : pathlib.Path
        Input MGF file.
    output : pathlib.Path
        Destination normalized CSV.
    temp_dir : pathlib.Path
        Per-job writable home and cache tree.
    runtime_python : pathlib.Path
        Python executable from the immutable pi-HelixNovo Pixi environment.
    filesystem_sandbox : bool, optional
        Whether to re-execute inside Landlock or Bubblewrap filesystem
        isolation.
    network_sandbox : bool, optional
        Whether to install and verify the syscall-level network filter.

    Returns
    -------
    int
        Number of normalized prediction rows.

    Raises
    ------
    ValueError
        If paths, model configuration, or row alignment are invalid.
    RuntimeError
        If the isolation self-test or model execution contract fails.
    """
    attestation_token = _sandbox_attestation_token(sandbox_probe)
    if not filesystem_sandbox and attestation_token is not None:
        raise RuntimeError("filesystem sandbox attestation requires filesystem isolation")
    if attestation_token is not None:
        sandbox_probe = _validate_sandbox_attestation(sandbox_probe, attestation_token)

    source = _existing_directory(source, "source")
    checkpoint = _existing_file(checkpoint, "checkpoint")
    config = _existing_file(config, "config")
    mgf = _existing_file(mgf, "mgf")
    runtime_python = _existing_file(runtime_python, "runtime_python")
    _validate_config(config, source)
    expected_rows = _count_spectra(mgf)

    output = Path(output)
    temp_dir = Path(temp_dir)
    if not output.is_absolute() or not temp_dir.is_absolute():
        raise ValueError("output and temp_dir must be absolute paths")
    if output.suffix.lower() != ".csv":
        raise ValueError("output must have a .csv suffix")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    output = output.parent.resolve(strict=True) / output.name
    temp_dir = _existing_directory(temp_dir, "temp_dir")
    output_stem = output.with_suffix("")
    native = Path(f"{output_stem}_denovo.txt")
    log_path = Path(f"{output_stem}.log")
    rank_pattern = f"{output_stem.name}_*_denovo.txt"
    stale_rank_outputs = sorted(output.parent.glob(rank_pattern))
    for candidate in (output, native, log_path, *stale_rank_outputs):
        if candidate.exists() or candidate.is_symlink():
            raise FileExistsError(f"refusing to use stale output path: {candidate}")

    writable = [output.parent, temp_dir]
    if filesystem_sandbox and attestation_token is None:
        sandbox_probe, attestation_token = _create_sandbox_attestation(writable)
        command = _reexec_command(
            source,
            checkpoint,
            config,
            mgf,
            output,
            temp_dir,
            runtime_python,
            sandbox_probe,
        )
        readonly = _trusted_readonly_paths(source, checkpoint, config, mgf, runtime_python)
        try:
            reexec = filesystem_reexec_argv(command, writable, [*readonly, sandbox_probe])
            environment = restricted_environment(os.environ, temp_dir)
            environment[_FILESYSTEM_SANDBOX_MARKER] = attestation_token
            os.execvpe(reexec[0], reexec, environment)  # noqa: S606
        finally:
            sandbox_probe.unlink(missing_ok=True)
        raise RuntimeError("filesystem-isolated re-exec unexpectedly returned")

    close_inherited_fds()
    if filesystem_sandbox:
        assert_filesystem_restricted(writable, sandbox_probe)
    if network_sandbox:
        install_network_filter()
        assert_network_denied()

    environment = restricted_environment(os.environ, temp_dir)
    environment.update(
        {
            "PATH": f"{runtime_python.parent}:/usr/bin:/bin",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONWARNINGS": "ignore",
            "MPLCONFIGDIR": str(temp_dir / "cache" / "matplotlib"),
            "NUMBA_CACHE_DIR": str(temp_dir / "cache" / "numba"),
        }
    )
    command = [
        str(runtime_python),
        "main.py",
        "--mode=denovo",
        f"--config={config}",
        "--gpu=0",
        f"--output={output}",
        f"--peak_path={mgf}",
        f"--model={checkpoint}",
    ]
    subprocess.run(  # noqa: S603
        command,
        cwd=source,
        env=environment,
        check=True,
        stdin=subprocess.DEVNULL,
        close_fds=True,
    )

    if native.is_symlink() or not native.is_file():
        raise RuntimeError(f"pi-HelixNovo2 did not produce a regular native output: {native}")
    remaining_rank_outputs = sorted(output.parent.glob(rank_pattern))
    if remaining_rank_outputs:
        raise RuntimeError(f"pi-HelixNovo2 left unmerged rank outputs: {remaining_rank_outputs}")
    observed_rows = convert_helixnovo2(native, output)
    if observed_rows != expected_rows:
        raise ValueError(f"prediction row mismatch for {mgf}: expected {expected_rows}, observed {observed_rows}")
    return observed_rows


@app.command()
def main(  # noqa: PLR0913
    source: Path = typer.Option(...),
    checkpoint: Path = typer.Option(...),
    config: Path = typer.Option(...),
    mgf: Path = typer.Option(...),
    output: Path = typer.Option(...),
    temp_dir: Path = typer.Option(...),
    runtime_python: Path = typer.Option(...),
    filesystem_sandbox: bool = typer.Option(  # noqa: FBT001
        True,  # noqa: FBT003
        "--filesystem-sandbox/--no-filesystem-sandbox",
    ),
    network_sandbox: bool = typer.Option(  # noqa: FBT001
        True,  # noqa: FBT003
        "--network-sandbox/--no-network-sandbox",
    ),
    sandbox_probe: Path | None = typer.Option(None, hidden=True),
) -> None:
    """Run and normalize one pi-HelixNovo2 MGF prediction."""
    typer.echo(
        run(
            source,
            checkpoint,
            config,
            mgf,
            output,
            temp_dir,
            runtime_python,
            filesystem_sandbox=filesystem_sandbox,
            network_sandbox=network_sandbox,
            sandbox_probe=sandbox_probe,
        )
    )


if __name__ == "__main__":
    app()
