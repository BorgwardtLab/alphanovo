"""Build the native MSFragger adapter for intact AlphaNovo peptides."""

import json
import subprocess
from pathlib import Path
from typing import BinaryIO

from loguru import logger

INDEX_POLICY = "native_reference_digestion_and_intact_alphanovo_additions"
ADAPTER_SOURCE = Path(__file__).with_name("IntactPeptideMSFragger.java")
FRAGPIPE_ENTRYPOINT = Path(__file__).with_name("MSFragger.java")
BOUNDARY = "XK"
AMINO_ACIDS = frozenset(b"ACDEFGHIKLMNPQRSTVWY")


def _write_entry(lines: list[bytes], handle: BinaryIO) -> tuple[int, int, int]:
    header = lines[0][1:].split()[0]
    decoy = header.startswith(b"rev_")
    alphanovo = header.removeprefix(b"rev_").startswith(b"a|")
    if alphanovo:
        sequence = b"".join(line.strip() for line in lines[1:])
        if not sequence or not set(sequence).issubset(AMINO_ACIDS):
            raise ValueError(f"AlphaNovo input must be an unencoded, intact amino-acid sequence: {header!r}")
        handle.write(lines[0].rstrip(b"\r\n") + b"\n" + BOUNDARY.encode() + sequence + b"\n")
    else:
        handle.writelines(lines)
    return int(decoy), int(alphanovo and not decoy), int(alphanovo and decoy)


def prepare_database(source: Path, destination: Path) -> str:
    """Encode intact AN entries after upstream target/decoy generation.

    Parameters
    ----------
    source : pathlib.Path
        Unencoded target/decoy FASTA. AlphaNovo targets start with
        ``a|`` (AlphaNovo candidates and entrapment sequences written by
        ``extend_fasta``) and their decoys with ``rev_a|``.
    destination : pathlib.Path
        New private search database. Reference blocks are written byte-for-byte;
        AN targets and decoys receive the same inert boundary prefix.

    Returns
    -------
    str
        Path of the encoded database.

    Notes
    -----
    Decoy generation stays upstream so reference sequences and decoy definitions
    remain unchanged. This encoding gives AN peptides internal-protein chemistry
    while the native adapter supplies their complete sequences directly.
    """
    destination.parent.mkdir(parents=True, exist_ok=False)
    records = decoys = an_targets = an_decoys = 0
    lines: list[bytes] = []
    with source.open("rb") as input_handle, destination.open("xb") as output_handle:
        for line in input_handle:
            if line.startswith(b">") and lines:
                decoy, target_an, decoy_an = _write_entry(lines, output_handle)
                records += 1
                decoys += decoy
                an_targets += target_an
                an_decoys += decoy_an
                lines.clear()
            if not lines and not line.startswith(b">"):
                raise ValueError("Search input must be a FASTA with a header before each sequence")
            lines.append(line)
        if lines:
            decoy, target_an, decoy_an = _write_entry(lines, output_handle)
            records += 1
            decoys += decoy
            an_targets += target_an
            an_decoys += decoy_an
    if not 0 < decoys < records or an_targets != an_decoys:
        raise ValueError("Search input requires reference/AN targets with their upstream rev_ decoys")
    return str(destination.resolve())


def _manifest_classpath(engine: Path) -> str:
    # JAR manifest lines have a byte limit; continuation lines start with a space.
    value = "Class-Path: " + engine.resolve().as_uri()
    return "\n ".join(value[start : start + 70] for start in range(0, len(value), 70))


def build_adapter(java_home: Path, engine: Path, output: Path) -> Path:
    """Compile an isolated wrapper that delegates scoring to the original engine.

    Parameters
    ----------
    java_home : pathlib.Path
        JDK containing ``javac``, ``jar`` and ``java``.
    engine : pathlib.Path
        Installed MSFragger JAR implementing the adapter's native API.
    output : pathlib.Path
        New private build directory. Existing builds are never overwritten.

    Returns
    -------
    pathlib.Path
        Executable wrapper JAR selected through FragPipe's private tools directory.
    """
    output = output.resolve()
    if output.is_relative_to(engine.resolve().parent):
        raise ValueError("Adapter outputs must be outside the installed tools directory")
    output.mkdir(parents=True, exist_ok=False)
    classes = output / "classes"
    classes.mkdir()
    sources = (ADAPTER_SOURCE, FRAGPIPE_ENTRYPOINT)
    manifest = output / "MANIFEST.MF"
    manifest.write_text(_manifest_classpath(engine) + "\n\n", encoding="ascii")
    adapter = output / "MSFragger-4.1-intact.jar"
    commands = [
        [
            str(java_home / "bin/javac"),
            "-cp",
            str(engine.resolve()),
            "-d",
            str(classes),
            *(str(source) for source in sources),
        ],
        [
            str(java_home / "bin/jar"),
            "--create",
            "--file",
            str(adapter),
            "--main-class",
            "MSFragger",
            "--manifest",
            str(manifest),
            "-C",
            str(classes),
            ".",
        ],
    ]
    with (output / "build.log").open("x") as log:
        for command in commands:
            subprocess.run(command, cwd=output, stdout=log, stderr=subprocess.STDOUT, check=True)  # noqa: S603
    logger.info("Built intact peptide adapter: {}", adapter)
    return adapter


def native_forms(
    java: Path,
    adapter: Path,
    parameters: Path,
    output: Path,
    *,
    source_specific: bool = True,
) -> Path:
    """Export native chemical forms and their permitted source occurrences.

    Parameters
    ----------
    java, adapter, parameters : pathlib.Path
        Frozen runtime, compiled adapter and engine parameter file.
    output : pathlib.Path
        New JSONL inventory, with a sibling execution log.
    source_specific : bool
        Use intact AlphaNovo input; false runs ordinary native digestion for comparison.

    Returns
    -------
    pathlib.Path
        Completed native form inventory.
    """
    command = [
        str(java),
        "-Xmx4G",
        "-jar",
        str(adapter.resolve()),
        "--export-forms",
        str(parameters.resolve()),
        str(output.resolve()),
    ]
    if not source_specific:
        command.append("--native")
    with output.with_suffix(".log").open("x") as log:
        subprocess.run(command, cwd=output.parent, stdout=log, stderr=subprocess.STDOUT, check=True)  # noqa: S603
    if not output.is_file():
        raise ValueError("Native peptide inventory did not complete")
    return output


def _parameters(path: Path) -> dict[str, str]:
    values = {}
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key in values:
            raise ValueError(f"Duplicate native search parameter: {key}")
        values[key] = value.strip()
    return values


def _validate_index_proof(stage: Path, path: Path) -> dict:
    proof = json.loads(path.read_text())
    if proof["status"] != "complete" or proof["engine_index_reused"] is not True:
        raise ValueError("MSFragger did not reuse its prepared intact peptide index")
    if proof["policy"] != INDEX_POLICY:
        raise ValueError("Intact index uses a different digestion policy")
    for name in ("parameters", "database", "cache"):
        if not Path(proof[name]).resolve().is_relative_to(stage):
            raise ValueError("Intact index input belongs to a different search workspace")
    if path.resolve() != Path(proof["cache"] + ".json"):
        raise ValueError("Intact index proof belongs to a different search workspace")
    return proof


def _proof_database(stage: Path, proof: dict, parameters: str, database: str, settings: dict) -> tuple[int | None, str]:
    actual = _parameters(Path(proof["parameters"]))
    actual_database = actual.pop("database_name")
    if actual != settings:
        raise ValueError("Intact index changed the executed native search parameters")
    source_parameters = proof.get("source_parameters", proof["parameters"])
    source_database = proof.get("source_database", proof["database"])
    resolved_database = (Path(source_parameters).parent / actual_database).resolve()
    if resolved_database != Path(source_database).resolve():
        raise ValueError("Intact index parameters name a different database")
    if source_database == database and source_parameters == parameters:
        return None, proof["database"]
    original = Path(source_database).resolve()
    parent = original.parent
    if (
        parent.parent != stage / "split_peptide_index_tempdir"
        or original.name != Path(database).name
        or Path(source_parameters).resolve() != parent / Path(parameters).name
    ):
        raise ValueError("Intact index shard belongs to a different batch")
    part = int(parent.name)
    if part < 0 or parent.name != str(part):
        raise ValueError("Intact index shard has an invalid part number")
    return part, proof["database"]


def _validate_shard_coverage(shards: dict[int, str], parts: int) -> None:
    if set(shards) != set(range(parts)):
        raise ValueError("Intact index proofs do not cover every expected database shard")


def _collect_shards(
    stage: Path, proofs: list[dict], parameters: str, database: str, settings: dict
) -> tuple[dict, bool]:
    shards, whole = {}, False
    for proof in proofs:
        part, shard = _proof_database(stage, proof, parameters, database, settings)
        if part is None:
            whole = True
        elif part in shards:
            raise ValueError("Intact index repeats a database shard")
        else:
            shards[part] = shard
    return shards, whole


def collect_index_proofs(stage: Path, *, parameters: Path, database: str, parts: int) -> list[str]:
    """Require each searched shard to have consumed its prepared native index.

    Parameters
    ----------
    stage : pathlib.Path
        Private search workspace, including FragPipe's database-splitting directory.
    parameters : pathlib.Path
        Executed full-database MSFragger parameter file.
    database : str
        This batch's private, encoded target/decoy FASTA.
    parts : int
        Database slice count from the executed FragPipe workflow.

    Returns
    -------
    list of str
        Paths of successful cache-load proofs.
    """
    stage = stage.resolve()
    if parts < 1:
        raise ValueError("The expected native database slice count must be positive")
    parameter_path = str(parameters.resolve())
    settings = _parameters(parameters)
    if (parameters.parent / settings.pop("database_name")).resolve() != Path(database).resolve():
        raise ValueError("Executed native parameters name a different batch database")
    manifests = sorted(stage.rglob("*.pepindex.json"))
    if not manifests:
        raise ValueError("Search has no proof of using the intact peptide index")
    proofs = [_validate_index_proof(stage, path) for path in manifests]
    expected = {Path(proof["cache"]).resolve() for proof in proofs}
    if {path.resolve() for path in stage.rglob("*.pepindex")} != expected:
        raise ValueError("Search contains an unverified peptide index")
    shards, whole = _collect_shards(stage, proofs, parameter_path, database, settings)
    if parts == 1:
        if not whole or shards:
            raise ValueError("Unsplit intact search must consume its complete batch database")
    else:
        if whole:
            raise ValueError("Split intact search contains an unexpected whole-database index")
        _validate_shard_coverage(shards, parts)
    return [str(path.resolve()) for path in manifests]


def validate_index_proof_manifest(stage: Path, command: list[str], parameters: Path, database: str, parts: int) -> None:
    """Validate recorded index proofs against the actual FragPipe launch.

    Parameters
    ----------
    stage : pathlib.Path
        Completed private search workspace.
    command : list of str
        Recorded FragPipe command with an explicit adapter override.
    parameters : pathlib.Path
        Executed native MSFragger parameters.
    database : str
        Path of the private target/decoy FASTA.
    parts : int
        Executed FragPipe database slice count.
    """
    proof = json.loads((stage / "intact_index_proofs.json").read_text())
    tools = Path(command[command.index("--config-tools-folder") + 1])
    selected = (tools / "MSFragger-4.1.jar").resolve()
    if selected != Path(proof["adapter"]).resolve():
        raise ValueError("Index proofs belong to a different launched adapter")
    verified = collect_index_proofs(stage, parameters=parameters, database=database, parts=parts)
    if verified != proof["proofs"]:
        raise ValueError("Searched intact indexes changed after completion")
