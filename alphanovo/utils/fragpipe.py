"""FragPipe runtimes, commands and private acquisition staging.

MSFragger writes its outputs next to each acquisition, so every search reads
the acquisitions from a private directory: copies on local scratch when a
scratch directory is available, and links to the originals otherwise.
"""

import os
import shutil
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from alphanovo.errors import InputFileError


@dataclass(frozen=True)
class FragPipeRuntime:
    """Explicit installed tools and resources for one FragPipe search.

    Parameters
    ----------
    fragpipe, tools, java_home : pathlib.Path
        FragPipe executable, tools directory and JDK root.
    ram_gb, threads : int
        FragPipe memory budget and available hardware threads.
    """

    fragpipe: Path
    tools: Path
    java_home: Path
    ram_gb: int
    threads: int


def fragpipe_command(runtime: FragPipeRuntime, workflow: Path, manifest: Path, stage: Path) -> list[str]:
    """Build a headless search command for FragPipe 22.

    Parameters
    ----------
    runtime : FragPipeRuntime
        Installed tools and explicit resource budget.
    workflow, manifest, stage : pathlib.Path
        Supplied workflow, acquisition manifest and workdir.

    Returns
    -------
    list of str
        FragPipe command line.
    """
    return [
        str(runtime.fragpipe),
        "--headless",
        "--config-python",
        sys.executable,
        "--workflow",
        str(workflow),
        "--manifest",
        str(manifest),
        "--workdir",
        str(stage),
        "--config-tools-folder",
        str(runtime.tools),
        "--ram",
        str(runtime.ram_gb),
        "--threads",
        str(runtime.threads),
    ]


def fragpipe_environment(java_home: Path, stage: Path, *, temporary_root: Path | None = None) -> dict[str, str]:
    """Configure Java and temporary files for a FragPipe search.

    Parameters
    ----------
    java_home, stage : pathlib.Path
        Installed JDK root and existing private search workspace.
    temporary_root : pathlib.Path or None, optional
        Private execution directory for temporary files. Defaults to the search
        workspace.

    Returns
    -------
    dict of str to str
        Process environment for FragPipe.
    """
    home = stage / "fragpipe_home"
    temporary = (stage if temporary_root is None else temporary_root) / "tmp"
    home.mkdir(mode=0o700, exist_ok=False)
    temporary.mkdir(mode=0o700, exist_ok=False)
    environment = os.environ.copy()
    environment["JAVA_HOME"] = str(java_home)
    environment["PATH"] = os.pathsep.join((str(java_home / "bin"), environment["PATH"]))
    options = environment.get("JAVA_OPTS", "")
    environment["JAVA_OPTS"] = f"{options} -Duser.home={home}".strip()
    jdk_options = environment.get("JDK_JAVA_OPTIONS", "")
    environment["JDK_JAVA_OPTIONS"] = f'{jdk_options} -Djava.io.tmpdir="{temporary}"'.strip()
    environment["TMPDIR"] = str(temporary)
    return environment


def write_fragpipe_manifest(acquisitions: Iterable[Path], experiment: str, path: Path) -> None:
    """Write a FragPipe manifest that places every DDA acquisition in one experiment.

    Acquisition links are kept rather than resolved, so a search can read a private link.

    Parameters
    ----------
    acquisitions : iterable of pathlib.Path
        DDA acquisitions in search order.
    experiment : str
        FragPipe experiment name of every acquisition.
    path : pathlib.Path
        Manifest to create.

    Example
    -------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from alphanovo.utils.fragpipe import write_fragpipe_manifest
    >>> directory = Path(tempfile.mkdtemp())
    >>> write_fragpipe_manifest([directory / "run.mzML"], "dda", directory / "search.fp-manifest")
    >>> (directory / "search.fp-manifest").read_text() == f"{directory / 'run.mzML'}\\tdda\\t\\tDDA\\n"
    True
    """
    with path.open("x", encoding="utf-8") as handle:
        handle.writelines(f"{acquisition.absolute()}\t{experiment}\t\tDDA\n" for acquisition in acquisitions)


def read_fragpipe_manifest(path: Path) -> list[Path]:
    """Read the acquisitions of a FragPipe manifest and require distinct basenames.

    Acquisitions are staged into one directory under their own names, so two
    rows with the same basename would silently overwrite each other. FragPipe
    reports missing files and malformed rows itself.

    Parameters
    ----------
    path : pathlib.Path
        Existing tab-delimited FragPipe manifest without a header.

    Returns
    -------
    list of pathlib.Path
        Absolute acquisition paths, in manifest order.

    Raises
    ------
    InputFileError
        If the manifest is empty or two acquisitions share a basename.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        files = [Path(line.split("\t", maxsplit=1)[0]).resolve() for line in handle if line.strip()]
    if not files:
        raise InputFileError(f"{path}: DDA acquisition manifest is empty")
    stems = [file.stem for file in files]
    repeated = sorted({stem for stem in stems if stems.count(stem) > 1})
    if repeated:
        raise InputFileError(f"{path}: acquisition basenames must be unique: {repeated}")
    return files


def _stage_acquisition(source: Path, destination: Path, *, copy: bool) -> str:
    if copy:
        shutil.copyfile(source, destination)
    else:
        destination.symlink_to(source.resolve())
    return str(destination)


def prepare_acquisitions(
    manifest: Path, stage: Path, *, acquisition_dir: Path, copy: bool
) -> tuple[str, dict[str, str]]:
    """Stage private acquisition copies or links and change only manifest path columns.

    Parameters
    ----------
    manifest, stage : pathlib.Path
        Frozen caller manifest and existing private search directory.
    acquisition_dir : pathlib.Path
        New private directory for staged acquisitions, inside either the shared
        search stage or its temporary scratch workspace.
    copy : bool
        Copy acquisitions, for temporary scratch, or link to the originals, for
        a durable search stage.

    Returns
    -------
    tuple of str and dict
        Durable private manifest path and execution acquisition paths.
    """
    acquisition_dir.mkdir(mode=0o700, exist_ok=False)
    private_manifest = stage / "search.fp-manifest"
    copies = {}
    with (
        manifest.open(newline="", encoding="utf-8") as input_handle,
        private_manifest.open("x", newline="", encoding="utf-8") as output_handle,
    ):
        for number, line in enumerate(input_handle):
            raw_path, separator, fields = line.partition("\t")
            source = Path(raw_path)
            destination = acquisition_dir / source.name
            copies[f"acquisition_{number}"] = _stage_acquisition(source, destination, copy=copy)
            output_handle.write(str(destination) + separator + fields)
    return str((private_manifest).resolve()), copies
