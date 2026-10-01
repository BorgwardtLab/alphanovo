"""Private FragPipe runtimes and verified acquisition staging."""

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from scripts.dda_search import peptide_inputs, protein_assignments, splitter

COPY_CHUNK_BYTES = 8 * 1024 * 1024
EXECUTION_LINE = re.compile(r"^([ \t]*([^=\r\n]+?)[ \t]*=)[^\r\n]*", re.MULTILINE)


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

    def __post_init__(self) -> None:
        if isinstance(self.ram_gb, bool) or not isinstance(self.ram_gb, int) or self.ram_gb < 1:
            raise ValueError("FragPipe RAM must be positive")
        if isinstance(self.threads, bool) or not isinstance(self.threads, int) or self.threads < 1:
            raise ValueError("FragPipe threads must be positive")


def prepare_fragpipe_tools(tools: Path, adapter: Path, stage: Path) -> Path:
    """Expose the wrapper as the sole MSFragger JAR in a new private tools view.

    Parameters
    ----------
    tools, adapter, stage : pathlib.Path
        Installed tools directory, compiled adapter and existing search workspace.

    Returns
    -------
    pathlib.Path
        Stage-local directory linking the adapter and other installed tools.
    """
    view = stage / "tools"
    view.mkdir(mode=0o700, exist_ok=False)
    for tool in sorted(tools.iterdir()):
        if tool.match("MSFragger*.jar"):
            continue
        if tool.name in {"msfragger_pep_split.py", "msfragger_pep_split.pyz"}:
            configuration = view / (tool.name + ".json")
            identities = {
                "installed_splitter": peptide_inputs.file_identity(tool),
                "splitter_producer": peptide_inputs.file_identity(Path(splitter.__file__)),
                "assignment_producer": peptide_inputs.file_identity(Path(protein_assignments.__file__)),
            }
            with configuration.open("x") as handle:
                json.dump(identities, handle, indent=2, sort_keys=True)
                handle.write("\n")
            source_root = Path(__file__).resolve().parents[2]
            with (view / tool.name).open("x") as handle:
                handle.write(
                    "import sys\nfrom pathlib import Path\n"
                    f"sys.path.insert(0, {str(source_root)!r})\n"
                    "from scripts.dda_search.splitter import run_splitter\n"
                    f"run_splitter(Path({str(configuration)!r}))\n"
                )
            continue
        (view / tool.name).symlink_to(tool.resolve(), target_is_directory=tool.is_dir())
    (view / "MSFragger-4.1.jar").symlink_to(adapter.resolve(strict=True))
    return view


def fragpipe_command(runtime: FragPipeRuntime, adapter: Path, workflow: Path, manifest: Path, stage: Path) -> list[str]:
    """Prepare private tools and build a headless search command for FragPipe 22.

    Parameters
    ----------
    runtime : FragPipeRuntime
        Installed tools and explicit resource budget.
    adapter, workflow, manifest, stage : pathlib.Path
        Private wrapper JAR, supplied workflow, acquisition manifest and workdir.

    Returns
    -------
    list of str
        Command selecting the wrapper through the private ``--config-tools-folder``.
    """
    tools = prepare_fragpipe_tools(runtime.tools, adapter, stage)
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
        str(tools),
        "--ram",
        str(runtime.ram_gb),
        "--threads",
        str(runtime.threads),
    ]


def fragpipe_environment(java_home: Path, stage: Path, *, temporary_root: Path | None = None) -> dict[str, str]:
    """Give the search its own Java home directory, temporary files and index proofs.

    Parameters
    ----------
    java_home, stage : pathlib.Path
        Installed JDK root and existing private search workspace.
    temporary_root : pathlib.Path or None, optional
        Private execution directory for temporary files. Defaults to the search
        workspace; Java home and index proofs always remain in that workspace.

    Returns
    -------
    dict of str to str
        Process environment for FragPipe and its native-index adapter.
    """
    if not stage.is_dir():
        raise FileNotFoundError(f"Search workspace does not exist: {stage}")
    home = stage / "fragpipe_home"
    temporary = (stage if temporary_root is None else temporary_root) / "tmp"
    home.mkdir(mode=0o700, exist_ok=False)
    temporary.mkdir(mode=0o700, exist_ok=False)
    environment = os.environ.copy()
    environment.pop("ALPHANOVO_DDA_SEARCH_PHASE_ONLY", None)
    environment.pop("ALPHANOVO_INTACT_MERGE_PENDING", None)
    environment["JAVA_HOME"] = str(java_home)
    environment["PATH"] = os.pathsep.join((str(java_home / "bin"), environment["PATH"]))
    options = environment.get("JAVA_OPTS", "")
    environment["JAVA_OPTS"] = f"{options} -Duser.home={home}".strip()
    jdk_options = environment.get("JDK_JAVA_OPTIONS", "")
    environment["JDK_JAVA_OPTIONS"] = f'{jdk_options} -Djava.io.tmpdir="{temporary}"'.strip()
    environment["TMPDIR"] = str(temporary)
    environment["ALPHANOVO_INTACT_PROOF_ROOT"] = str(stage / "intact_indices")
    environment["ALPHANOVO_DDA_PYTHON"] = sys.executable
    source_root = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = os.pathsep.join((source_root, environment.get("PYTHONPATH", "")))
    return environment


def execution_phases(command: list[str], workflow: Path, stage: Path) -> list[dict]:
    """Separate native search from confidence without changing scientific fields.

    Parameters
    ----------
    command : list of str
        Prepared FragPipe command with its private tools and acquisition manifest.
    workflow, stage : pathlib.Path
        Database-adjusted caller workflow and existing private output directory.

    Returns
    -------
    list of dict
        Ordered commands and bound workflows. Confidence is included when any
        original execution flag besides MSFragger is enabled.
    """
    with workflow.open(newline="", encoding="utf-8") as handle:
        contents = handle.read()
    flags = {}
    for match in EXECUTION_LINE.finditer(contents):
        key = match[2].strip()
        if ".run-" in key or ".run_" in key or key.startswith("run-"):
            if key in flags:
                raise ValueError(f"Repeated FragPipe execution field: {key}")
            value = match[0].split("=", 1)[1].strip()
            if value not in {"true", "false"}:
                raise ValueError(f"FragPipe execution field must be boolean: {key}={value}")
            flags[key] = value
    if flags.get("msfragger.run-msfragger") != "true":
        raise ValueError("Fresh intact DDA searches require msfragger.run-msfragger=true")
    definitions = [("native_search", "native-search.workflow", dict.fromkeys(flags, "false"))]
    definitions[0][2]["msfragger.run-msfragger"] = "true"
    if any(value == "true" for key, value in flags.items() if key != "msfragger.run-msfragger"):
        definitions.append(("confidence", "confidence.workflow", flags | {"msfragger.run-msfragger": "false"}))
    phases = []
    for phase, filename, values in definitions:
        rewritten = EXECUTION_LINE.sub(
            lambda match: match[1] + values[match[2].strip()] if match[2].strip() in values else match[0], contents
        )
        destination = stage / filename
        with destination.open("x", newline="", encoding="utf-8") as handle:
            handle.write(rewritten)
        phase_command = command.copy()
        phase_command[phase_command.index("--workflow") + 1] = str(destination)
        phases.append({"phase": phase, "command": phase_command, "workflow": peptide_inputs.file_identity(destination)})
    return phases


def read_fragpipe_manifest(path: Path) -> list[Path]:
    """Validate every acquisition row before running or submitting the search.

    Parameters
    ----------
    path : pathlib.Path
        Existing tab-delimited FragPipe manifest without a header.

    Returns
    -------
    list of pathlib.Path
        Absolute existing DDA acquisition paths, in manifest order.
    """
    files = []
    basenames, acquisitions = set(), set()
    with path.open(newline="", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            row = line.rstrip("\r\n").split("\t")
            if len(row) != 4 or row[3] != "DDA":
                raise ValueError(f"{path}:{number}: require four manifest columns ending in DDA")
            raw = Path(row[0])
            if not raw.is_absolute():
                raise ValueError(f"{path}:{number}: acquisition path must be absolute")
            if not raw.is_file():
                raise FileNotFoundError(f"{path}:{number}: require an existing regular acquisition file: {raw}")
            if raw.stem in basenames or raw.resolve() in acquisitions:
                raise ValueError(f"{path}:{number}: acquisition basenames must be unique: {raw.stem}")
            basenames.add(raw.stem)
            acquisitions.add(raw.resolve())
            files.append(raw.resolve())
    if not files:
        raise ValueError("DDA acquisition manifest is empty")
    return files


def _copy_acquisition(identity: dict, destination: Path) -> dict:
    source = Path(identity["path"])
    before = source.stat()
    if (before.st_size, before.st_mtime_ns) != (identity["size"], identity["mtime_ns"]):
        raise ValueError(f"DDA acquisition changed before staging: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as input_handle, destination.open("xb") as output_handle:
        while chunk := input_handle.read(COPY_CHUNK_BYTES):
            output_handle.write(chunk)
            digest.update(chunk)
    after = source.stat()
    before_metadata = (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_ino, before.st_dev)
    after_metadata = (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_ino, after.st_dev)
    if digest.hexdigest() != identity["sha256"] or before_metadata != after_metadata:
        raise ValueError(f"DDA acquisition changed while staging: {source}")
    copied = destination.stat()
    if copied.st_size != identity["size"]:
        raise ValueError(f"Staged DDA acquisition has an incorrect size: {destination}")
    return {
        "path": str(destination.resolve()),
        "size": copied.st_size,
        "mtime_ns": copied.st_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def prepare_acquisitions(
    manifest: Path, stage: Path, bindings: dict[str, dict], *, acquisition_dir: Path
) -> tuple[dict, dict[str, dict]]:
    """Stage verified acquisition copies and change only manifest path columns.

    Parameters
    ----------
    manifest, stage : pathlib.Path
        Frozen caller manifest and existing private search directory.
    bindings : dict
        Original manifest and acquisition identities recorded before execution.
    acquisition_dir : pathlib.Path
        New private directory for copied acquisitions, inside either the shared
        search stage or its temporary scratch workspace.

    Returns
    -------
    tuple of dict and dict
        Identity of the durable private manifest and identities of the execution
        acquisitions passed to FragPipe.
    """
    peptide_inputs.validate_file_identity(bindings["fragpipe_manifest"], "DDA acquisition manifest")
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
            identity = bindings[f"acquisition_{number}"]
            if not separator or str(source.resolve()) != identity["path"]:
                raise ValueError("DDA acquisition manifest changed before staging")
            destination = acquisition_dir / source.name
            copies[f"acquisition_{number}"] = _copy_acquisition(identity, destination)
            output_handle.write(str(destination) + separator + fields)
    peptide_inputs.validate_file_identity(bindings["fragpipe_manifest"], "DDA acquisition manifest")
    return peptide_inputs.file_identity(private_manifest), copies
