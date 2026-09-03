"""Audit and sanitize untrusted pi-HelixNovo2 benchmark artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
import zlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import torch
import typer

ARCHIVE_PREFIX = "Evaluation_on_MassIVE-KB_dataset/"
PINNED_ARCHIVE_SIZE = 1_558_588_729
PINNED_ARCHIVE_MD5 = "f1c711b0556814c49fc635717147efc3"
PINNED_CHECKPOINT_MEMBER = "Evaluation_on_MassIVE-KB_dataset/ModelWeights/pi-helixnovo2_massivekb.ckpt"
PINNED_CHECKPOINT_SIZE = 493_053_521
MAX_TOTAL_UNCOMPRESSED_SIZE = 16 * 1024**3
MAX_TOTAL_COMPRESSION_RATIO = 20
MAX_MEMBER_COMPRESSION_RATIO = 100
SUPPORTED_ZIP_COMPRESSION = frozenset({zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED})
READ_CHUNK_SIZE = 8 * 1024 * 1024
RUNTIME_FILES = ("main.py", "version.py", "__init__.py", "config.yaml")
RUNTIME_DIRS = ("denovo", "depthcharge", "data")
REQUIRED_RUNTIME_FILES = ("main.py", "version.py", "config.yaml")
EXCLUDED_RUNTIME_DIRECTORIES = frozenset({".ipynb_checkpoints", "__pycache__"})
PINNED_SOURCE_COMMIT = "d72474eaecb6f713db91a218b43e936338a6a401"
PINNED_SANITIZED_CHECKPOINT_NAME = "pi-helixnovo2_massivekb.sanitized.ckpt"
SAFE_SCALARS = (str, int, float, bool, type(None))

PATTERNS = {
    "network-literal": re.compile(r"(?i)(?:https?|ftp)://|\bwww\.|\b(?:curl|wget)\b"),
    "process-execution": re.compile(r"\b(?:subprocess|os\.system|os\.popen|exec\s*\(|eval\s*\()"),
    "credential-access": re.compile(
        r"(?i)\b(?:api[_-]?token|access[_-]?token|auth[_-]?token|password|secret|credential|ssh|metadata\.google)\b"
    ),
    "destructive-filesystem": re.compile(
        r"\b(?:rmtree|unlink|chmod|chown|rename)\s*\(|(?<!\.)\bremove\s*\(|\bos\.(?:remove|replace)\s*\("
    ),
    "prompt-injection": re.compile(
        r"(?i)(?:ignore previous|system prompt|assistant:|follow these instructions|agent must)"
    ),
}

_TEXT_REPLACEMENTS = (
    (
        "gleams-mzml-reference",
        PurePosixPath("depthcharge/data/parsers.py"),
        (
            "https://github.com/bittremieux/GLEAMS/blob/\n"
            "    8831ad6b7a5fc391f8d3b79dec976b51a2279306/gleams/\n"
            "    ms_io/mzml_io.py#L82-L85"
        ),
        ("GLEAMS commit 8831ad6b7a5fc391f8d3b79dec976b51a2279306,\n    gleams/ms_io/mzml_io.py lines 82-85"),
    ),
    (
        "gleams-spectrum-reference",
        PurePosixPath("depthcharge/similarity.py"),
        "https://github.com/bittremieux/GLEAMS/blob/master/gleams/feature/spectrum.py#L154",
        "GLEAMS gleams/feature/spectrum.py line 154",
    ),
    (
        "single-device-inference",
        PurePosixPath("denovo/model_runner.py"),
        (
            '        gpus=config["gpu"],\n'
            '        logger=config["logger"],\n'
            '        max_epochs=config["max_epochs"],\n'
            '        num_sanity_val_steps=config["num_sanity_val_steps"],\n'
            "        strategy=DDPStrategy(find_unused_parameters=False, static_graph=True),\n"
        ),
        (
            '        gpus=config["gpu"],\n'
            '        logger=config["logger"],\n'
            '        max_epochs=config["max_epochs"],\n'
            '        num_sanity_val_steps=config["num_sanity_val_steps"],\n'
        ),
    ),
)

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class AuditFinding:
    """Represent one deterministic source-audit match.

    Attributes
    ----------
    category : str
        Risk category matched by the scanner.
    path : pathlib.Path
        File containing the match.
    line : int
        One-based line number containing the match.
    evidence : str
        Matched source line with surrounding whitespace removed.
    """

    category: str
    path: Path
    line: int
    evidence: str


def verify_file(path: Path, expected_size: int, expected_md5: str) -> dict[str, object]:
    """Verify an artifact's exact size and publisher-provided MD5 checksum.

    Parameters
    ----------
    path : pathlib.Path
        Regular artifact file to stream and verify.
    expected_size : int
        Required byte size.
    expected_md5 : str
        Required lowercase MD5 hexadecimal digest.

    Returns
    -------
    dict[str, object]
        Observed path, size, MD5 digest, and SHA-256 digest.

    Raises
    ------
    ValueError
        If the path is not a regular file or either expected value differs.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"artifact is not a regular file: {path}")

    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    observed_size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(READ_CHUNK_SIZE):
            observed_size += len(chunk)
            md5.update(chunk)
            sha256.update(chunk)

    observed_md5 = md5.hexdigest()
    observed_sha256 = sha256.hexdigest()
    if observed_size != expected_size:
        raise ValueError(f"size mismatch for {path}: expected {expected_size}, observed {observed_size}")
    if observed_md5 != expected_md5:
        raise ValueError(f"MD5 mismatch for {path}: expected {expected_md5}, observed {observed_md5}")
    return {
        "path": str(path),
        "size": observed_size,
        "md5": observed_md5,
        "sha256": observed_sha256,
    }


def validate_archive_members(infos: list[zipfile.ZipInfo]) -> None:
    """Validate all ZIP members before any extraction occurs.

    Parameters
    ----------
    infos : list[zipfile.ZipInfo]
        Complete archive member inventory.

    Raises
    ------
    ValueError
        If a member is duplicated, escapes the approved prefix, uses an
        ambiguous path, or represents a symlink or special Unix file.
    """
    seen: set[str] = set()
    for info in infos:
        name = info.orig_filename
        reason = _unsafe_archive_reason(name, info, seen)
        if reason is not None:
            raise ValueError(f"unsafe archive member {name!r}: {reason}")
        seen.add(name)
    _validate_archive_inventory_limits(infos)


def _unsafe_archive_reason(name: str, info: zipfile.ZipInfo, seen: set[str]) -> str | None:
    if name in seen:
        return "duplicate name"
    reason = _unsafe_archive_path_reason(name)
    if reason is None and info.flag_bits & 0x1:
        reason = "encrypted member"
    if reason is None and info.compress_type not in SUPPORTED_ZIP_COMPRESSION:
        reason = f"unsupported compression method {info.compress_type}"
    if reason is None and (info.file_size < 0 or info.compress_size < 0):
        reason = "negative size"
    if reason is None and info.file_size and info.compress_size == 0:
        reason = "non-empty member has zero compressed size"
    if reason is None and info.compress_size and info.file_size / info.compress_size > MAX_MEMBER_COMPRESSION_RATIO:
        reason = "compression ratio exceeds member limit"
    return _unsafe_archive_mode_reason(name, info) if reason is None else reason


def _unsafe_archive_path_reason(name: str) -> str | None:
    if not name or "\x00" in name:
        return "empty or NUL-containing name"
    if "\\" in name:
        return "backslash path separator"
    member_path = PurePosixPath(name)
    if member_path.is_absolute() or ".." in member_path.parts:
        return "absolute or traversing path"
    trimmed_name = name.removesuffix("/")
    if any(part in {"", ".", ".."} for part in trimmed_name.split("/")):
        return "ambiguous path component"
    if not name.startswith(ARCHIVE_PREFIX):
        return f"path is outside {ARCHIVE_PREFIX!r}"
    return None


def _unsafe_archive_mode_reason(name: str, info: zipfile.ZipInfo) -> str | None:
    mode = (info.external_attr >> 16) & 0xFFFF
    file_type = stat.S_IFMT(mode)
    if file_type == stat.S_IFLNK:
        return "symlink"
    if file_type not in {0, stat.S_IFREG, stat.S_IFDIR}:
        return f"unsupported Unix file type {file_type:#o}"
    if file_type == stat.S_IFDIR and not name.endswith("/"):
        return "directory lacks trailing slash"
    if file_type == stat.S_IFREG and name.endswith("/"):
        return "regular file has directory name"
    return None


def _validate_archive_inventory_limits(infos: list[zipfile.ZipInfo]) -> None:
    total_uncompressed = sum(info.file_size for info in infos)
    total_compressed = sum(info.compress_size for info in infos)
    if total_uncompressed > MAX_TOTAL_UNCOMPRESSED_SIZE:
        raise ValueError(
            "unsafe archive inventory: total uncompressed size "
            f"{total_uncompressed} exceeds {MAX_TOTAL_UNCOMPRESSED_SIZE}"
        )
    if total_uncompressed and (
        total_compressed == 0 or total_uncompressed / total_compressed > MAX_TOTAL_COMPRESSION_RATIO
    ):
        raise ValueError("unsafe archive inventory: total compression ratio exceeds limit")


def extract_pinned_checkpoint(archive_path: Path, destination: Path) -> dict[str, object]:
    """Verify the pinned archive and atomically stream its sole checkpoint.

    Parameters
    ----------
    archive_path : pathlib.Path
        Published ``Evaluation_on_MassIVE-KB_dataset.zip`` artifact.
    destination : pathlib.Path
        Atomic destination for the untrusted checkpoint bytes.

    Returns
    -------
    dict[str, object]
        Archive hashes and selected checkpoint identity, size, CRC, and SHA-256.

    Raises
    ------
    ValueError
        If publisher metadata, archive inventory, selected-member identity, or
        streamed checkpoint bytes violate the pinned contract.
    """
    if archive_path.resolve() == destination.resolve():
        raise ValueError("archive and checkpoint destination must differ")
    archive_manifest = verify_file(archive_path, PINNED_ARCHIVE_SIZE, PINNED_ARCHIVE_MD5)

    with zipfile.ZipFile(archive_path, mode="r") as archive:
        infos = archive.infolist()
        validate_archive_members(infos)
        selected = [info for info in infos if info.orig_filename == PINNED_CHECKPOINT_MEMBER]
        if len(selected) != 1:
            raise ValueError(f"archive must contain exactly one pinned checkpoint; observed {len(selected)}")
        checkpoint_info = selected[0]
        if checkpoint_info.file_size != PINNED_CHECKPOINT_SIZE:
            raise ValueError(
                "pinned checkpoint size mismatch: "
                f"expected {PINNED_CHECKPOINT_SIZE}, observed {checkpoint_info.file_size}"
            )
        checkpoint_sha256 = _stream_zip_member_atomic(archive, checkpoint_info, destination)

    return {
        "archive_size": archive_manifest["size"],
        "archive_md5": archive_manifest["md5"],
        "archive_sha256": archive_manifest["sha256"],
        "member": checkpoint_info.orig_filename,
        "member_size": checkpoint_info.file_size,
        "member_crc32": f"{checkpoint_info.CRC:08x}",
        "checkpoint_sha256": checkpoint_sha256,
    }


def _stream_zip_member_atomic(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    destination: Path,
) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary_path = Path(temporary_name)
    digest = hashlib.sha256()
    crc = 0
    observed_size = 0
    try:
        with archive.open(info, mode="r") as source, os.fdopen(file_descriptor, "wb") as output:
            while chunk := source.read(READ_CHUNK_SIZE):
                observed_size += len(chunk)
                _validate_zip_stream_progress(observed_size, info.file_size)
                crc = zlib.crc32(chunk, crc)
                digest.update(chunk)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        _validate_zip_stream_completion(observed_size, info.file_size, crc, info.CRC)
        temporary_path.replace(destination)
        return digest.hexdigest()
    except BaseException:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _validate_zip_stream_progress(observed_size: int, expected_size: int) -> None:
    if observed_size > expected_size:
        raise ValueError("checkpoint stream exceeded declared size")


def _validate_zip_stream_completion(
    observed_size: int,
    expected_size: int,
    observed_crc: int,
    expected_crc: int,
) -> None:
    if observed_size != expected_size:
        raise ValueError(f"checkpoint stream size mismatch: expected {expected_size}, observed {observed_size}")
    if observed_crc & 0xFFFFFFFF != expected_crc:
        raise ValueError("checkpoint CRC checksum mismatch")


def scan_tree(root: Path, *, runtime: bool) -> list[AuditFinding]:
    """Scan regular UTF-8 files for security-relevant literal patterns.

    Parameters
    ----------
    root : pathlib.Path
        Directory tree to inspect without following symlinks.
    runtime : bool
        Require every regular runtime file to be valid UTF-8. Quarantine scans
        skip binary files after checking a bounded sample.

    Returns
    -------
    list[AuditFinding]
        Findings in deterministic path, line, and category order.

    Raises
    ------
    ValueError
        If the root or one of its members is unsafe, or runtime text cannot be
        decoded as UTF-8.
    """
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"scan root is not a regular directory: {root}")

    findings: list[AuditFinding] = []
    for path, mode in _walk_tree(root):
        if stat.S_ISLNK(mode):
            raise ValueError(f"symlink encountered during tree scan: {path}")
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"special file encountered during tree scan: {path}")

        text = _read_audit_text(path, runtime=runtime)
        if text is None:
            continue
        for line_number, line in enumerate(text.splitlines(), start=1):
            for category, pattern in PATTERNS.items():
                if pattern.search(line):
                    findings.append(
                        AuditFinding(
                            category=category,
                            path=path,
                            line=line_number,
                            evidence=line.strip(),
                        )
                    )
    return findings


def _walk_tree(
    root: Path,
    *,
    excluded_directory_names: frozenset[str] = frozenset(),
    exclude_hidden_directories: bool = False,
) -> Iterator[tuple[Path, int]]:
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as iterator:
            entries = sorted(iterator, key=lambda entry: entry.name)
            inspected = [(Path(entry.path), entry.name, entry.stat(follow_symlinks=False).st_mode) for entry in entries]

        child_directories: list[Path] = []
        for path, name, mode in inspected:
            yield path, mode
            if not stat.S_ISDIR(mode):
                continue
            if name in excluded_directory_names or (exclude_hidden_directories and name.startswith(".")):
                continue
            child_directories.append(path)
        pending.extend(reversed(child_directories))


def _read_audit_text(path: Path, *, runtime: bool) -> str | None:
    with path.open("rb") as handle:
        sample = handle.read(8192)
        if not runtime and b"\x00" in sample:
            return None
        remainder = handle.read()
    try:
        return (sample + remainder).decode("utf-8")
    except UnicodeDecodeError as error:
        if runtime:
            raise ValueError(f"runtime file is not UTF-8 text: {path}") from error
        return None


def stage_runtime(
    source_root: Path,
    checkpoint: Path,
    runtime_root: Path,
    *,
    archive_manifest: Mapping[str, object] | None = None,
    sanitization_manifest: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Stage a clean inference-only source tree and sanitized checkpoint.

    Parameters
    ----------
    source_root : pathlib.Path
        Quarantined upstream source root.
    checkpoint : pathlib.Path
        Checkpoint already sanitized by :func:`sanitize_checkpoint`.
    runtime_root : pathlib.Path
        New runtime directory to create atomically.
    archive_manifest : collections.abc.Mapping[str, object], optional
        Pinned archive verification record produced by
        :func:`extract_pinned_checkpoint`.
    sanitization_manifest : collections.abc.Mapping[str, object], optional
        Checkpoint rewrite record produced by :func:`sanitize_checkpoint`.

    Returns
    -------
    dict[str, object]
        Provenance manifest containing the source commit and staged file hashes.

    Raises
    ------
    ValueError
        If an input, worker configuration, source member, or runtime scan is
        unsafe.
    FileExistsError
        If ``runtime_root`` already exists.
    """
    _require_regular_directory(source_root, "source root")
    _require_regular_file(checkpoint, "checkpoint")
    if os.path.lexists(runtime_root):
        raise FileExistsError(f"runtime root already exists: {runtime_root}")
    if checkpoint.name in {"source", "provenance.json"}:
        raise ValueError(f"unsafe checkpoint filename: {checkpoint.name}")

    runtime_root.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(
            prefix=f".{runtime_root.name}.",
            suffix=".tmp",
            dir=runtime_root.parent,
        )
    )
    manifest: dict[str, object]
    try:
        runtime_source = temporary_root / "source"
        runtime_source.mkdir()
        text_replacements = _copy_runtime_source(source_root, runtime_source)
        staged_checkpoint = temporary_root / checkpoint.name
        shutil.copyfile(checkpoint, staged_checkpoint)

        allowed_runtime_findings = _require_clean_runtime(
            scan_tree(runtime_source, runtime=True),
            runtime_source,
        )

        files = _hash_regular_tree(temporary_root)
        manifest = {
            "schema_version": 1,
            "source_commit": _read_source_commit(source_root),
            "archive": None if archive_manifest is None else dict(archive_manifest),
            "checkpoint_sanitization": (None if sanitization_manifest is None else dict(sanitization_manifest)),
            "files": files,
            "text_replacements": text_replacements,
            "allowed_runtime_findings": allowed_runtime_findings,
        }
        _atomic_write_json(temporary_root / "provenance.json", manifest)
        temporary_root.replace(runtime_root)
    except BaseException:
        if temporary_root.exists():
            shutil.rmtree(temporary_root)
        raise
    else:
        return manifest


def prepare_runtime(source_root: Path, archive_path: Path, runtime_root: Path) -> dict[str, object]:
    """Build a verified runtime from the pinned source and published archive.

    Parameters
    ----------
    source_root : pathlib.Path
        Quarantined upstream checkout at :data:`PINNED_SOURCE_COMMIT`.
    archive_path : pathlib.Path
        Published checkpoint archive with pinned size and MD5.
    runtime_root : pathlib.Path
        New runtime directory to publish atomically.

    Returns
    -------
    dict[str, object]
        Complete staged provenance manifest.

    Raises
    ------
    ValueError
        If the source, archive, checkpoint, or staged runtime violates the
        pinned contract.
    FileExistsError
        If ``runtime_root`` already exists.
    """
    _require_regular_directory(source_root, "source root")
    if _read_source_commit(source_root) != PINNED_SOURCE_COMMIT:
        raise ValueError(f"source root is not at pinned source commit {PINNED_SOURCE_COMMIT}")
    if os.path.lexists(runtime_root):
        raise FileExistsError(f"runtime root already exists: {runtime_root}")

    runtime_root.parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(
        tempfile.mkdtemp(
            prefix=f".{runtime_root.name}.prepare.",
            suffix=".tmp",
            dir=runtime_root.parent,
        )
    )
    try:
        published_checkpoint = workspace / "published.ckpt"
        archive_manifest = extract_pinned_checkpoint(archive_path, published_checkpoint)
        sanitized_checkpoint = workspace / PINNED_SANITIZED_CHECKPOINT_NAME
        sanitization_manifest = sanitize_checkpoint(published_checkpoint, sanitized_checkpoint)
        prepared_runtime = workspace / "runtime"
        manifest = stage_runtime(
            source_root,
            sanitized_checkpoint,
            prepared_runtime,
            archive_manifest=archive_manifest,
            sanitization_manifest=sanitization_manifest,
        )
        verify_runtime(prepared_runtime)
        if os.path.lexists(runtime_root):
            raise FileExistsError(f"runtime root already exists: {runtime_root}")
        prepared_runtime.replace(runtime_root)
        return manifest
    finally:
        if workspace.exists():
            shutil.rmtree(workspace)


def verify_runtime(runtime_root: Path) -> dict[str, object]:
    """Verify a complete staged runtime before executing upstream code.

    Parameters
    ----------
    runtime_root : pathlib.Path
        Runtime directory produced by :func:`prepare_runtime`.

    Returns
    -------
    dict[str, object]
        Verified file count, pinned source commit, and state-dictionary digest.

    Raises
    ------
    ValueError
        If layout, provenance, hashes, source dispositions, configuration, or
        checkpoint safety differs from the reviewed contract.
    """
    _require_regular_directory(runtime_root, "runtime root")
    actual_files = _inspect_runtime_layout(runtime_root)
    provenance_path = runtime_root / "provenance.json"
    provenance = _load_json_object(provenance_path, "runtime provenance")
    files, archive, sanitization, recorded_findings = _validate_provenance(provenance)

    payload_files = actual_files - {"provenance.json"}
    if payload_files != set(files):
        missing = sorted(set(files) - payload_files)
        extra = sorted(payload_files - set(files))
        raise ValueError(f"runtime file inventory mismatch: missing={missing}, extra={extra}")
    for relative_path, expected_sha256 in sorted(files.items()):
        observed_sha256 = _sha256_file(runtime_root / relative_path)
        if observed_sha256 != expected_sha256:
            raise ValueError(
                f"runtime SHA-256 mismatch for {relative_path}: expected {expected_sha256}, observed {observed_sha256}"
            )

    runtime_source = runtime_root / "source"
    observed_findings = _require_clean_runtime(scan_tree(runtime_source, runtime=True), runtime_source)
    if observed_findings != recorded_findings:
        raise ValueError("runtime allowed-finding disposition differs from provenance")
    _validate_runtime_config(runtime_source / "config.yaml")

    checkpoint_path = runtime_root / PINNED_SANITIZED_CHECKPOINT_NAME
    _require_safe_checkpoint_globals(checkpoint_path, context=" during runtime verification")
    _, state_dict = _load_checkpoint_payload(checkpoint_path, root_label="sanitized checkpoint")
    observed_state_dict_sha256 = state_dict_digest(state_dict)
    if observed_state_dict_sha256 != sanitization["state_dict_sha256"]:
        raise ValueError("runtime checkpoint state_dict digest differs from provenance")
    if archive["checkpoint_sha256"] != sanitization["source_sha256"]:
        raise ValueError("runtime archive and checkpoint sanitization provenance do not link")

    return {
        "checkpoint_state_dict_sha256": observed_state_dict_sha256,
        "files_verified": len(files),
        "source_commit": PINNED_SOURCE_COMMIT,
    }


def _inspect_runtime_layout(runtime_root: Path) -> set[str]:
    files: set[str] = set()
    directories: set[str] = set()
    for path, mode in _walk_tree(runtime_root):
        relative_path = path.relative_to(runtime_root)
        relative = relative_path.as_posix()
        if stat.S_ISLNK(mode):
            raise ValueError(f"symlink encountered in runtime: {relative}")
        if stat.S_ISDIR(mode):
            _validate_runtime_directory(relative_path)
            directories.add(relative)
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"special file encountered in runtime: {relative}")
        _validate_runtime_file(relative_path)
        files.add(relative)

    required_directories = {"source", *(f"source/{name}" for name in RUNTIME_DIRS)}
    missing_directories = sorted(required_directories - directories)
    if missing_directories:
        raise ValueError(f"runtime is missing required directories: {missing_directories}")
    required_files = {
        "provenance.json",
        PINNED_SANITIZED_CHECKPOINT_NAME,
        *(f"source/{name}" for name in REQUIRED_RUNTIME_FILES),
    }
    missing_files = sorted(required_files - files)
    if missing_files:
        raise ValueError(f"runtime is missing required files: {missing_files}")
    return files


def _validate_runtime_directory(relative_path: Path) -> None:
    parts = relative_path.parts
    if parts == ("source",):
        return
    if len(parts) >= 2 and parts[0] == "source" and parts[1] in RUNTIME_DIRS:
        if any(part.startswith(".") or part in EXCLUDED_RUNTIME_DIRECTORIES for part in parts[2:]):
            raise ValueError(f"unexpected runtime directory: {relative_path.as_posix()}")
        return
    raise ValueError(f"unexpected runtime directory: {relative_path.as_posix()}")


def _validate_runtime_file(relative_path: Path) -> None:
    parts = relative_path.parts
    if parts in {
        ("provenance.json",),
        (PINNED_SANITIZED_CHECKPOINT_NAME,),
    }:
        return
    if len(parts) == 2 and parts[0] == "source" and parts[1] in RUNTIME_FILES:
        return
    if (
        len(parts) >= 3
        and parts[0] == "source"
        and parts[1] in RUNTIME_DIRS
        and relative_path.suffix == ".py"
        and not any(part.startswith(".") or part in EXCLUDED_RUNTIME_DIRECTORIES for part in parts[2:])
    ):
        return
    raise ValueError(f"unexpected runtime file: {relative_path.as_posix()}")


def _load_json_object(path: Path, label: str) -> dict[str, object]:
    _require_regular_file(path, label)

    def reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} contains duplicate key {key!r}")
            result[key] = value
        return result

    try:
        payload = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not valid UTF-8 JSON") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")  # noqa: TRY004
    return payload


def _validate_provenance(
    provenance: dict[str, object],
) -> tuple[dict[str, str], dict[str, object], dict[str, object], list[dict[str, object]]]:
    expected_keys = {
        "schema_version",
        "source_commit",
        "archive",
        "checkpoint_sanitization",
        "files",
        "text_replacements",
        "allowed_runtime_findings",
    }
    if set(provenance) != expected_keys:
        raise ValueError(
            f"runtime provenance schema keys differ: expected={sorted(expected_keys)}, observed={sorted(provenance)}"
        )
    if (
        not isinstance(provenance["schema_version"], int)
        or isinstance(provenance["schema_version"], bool)
        or provenance["schema_version"] != 1
    ):
        raise ValueError("runtime provenance schema_version must be 1")
    if provenance["source_commit"] != PINNED_SOURCE_COMMIT:
        raise ValueError(f"runtime provenance must record pinned source commit {PINNED_SOURCE_COMMIT}")

    files = _validate_file_provenance(provenance["files"])
    archive = _validate_archive_provenance(provenance["archive"])
    sanitization = _validate_sanitization_provenance(
        provenance["checkpoint_sanitization"],
        files,
    )
    _validate_replacement_provenance(provenance["text_replacements"], files)
    recorded_findings = _validate_finding_provenance(provenance["allowed_runtime_findings"])
    return files, archive, sanitization, recorded_findings


def _validate_file_provenance(value: object) -> dict[str, str]:
    raw_files = value
    if not isinstance(raw_files, dict) or not raw_files:
        raise ValueError("runtime provenance files must be a non-empty object")
    files: dict[str, str] = {}
    for path, digest in raw_files.items():
        if not isinstance(path, str) or not _is_safe_manifest_path(path):
            raise ValueError(f"unsafe runtime provenance file path: {path!r}")
        files[path] = _require_hex_digest(digest, 64, f"SHA-256 for {path}")
    return files


def _validate_archive_provenance(value: object) -> dict[str, object]:
    archive = _require_object_keys(
        value,
        {
            "archive_size",
            "archive_md5",
            "archive_sha256",
            "member",
            "member_size",
            "member_crc32",
            "checkpoint_sha256",
        },
        "runtime archive provenance",
    )
    if archive["archive_size"] != PINNED_ARCHIVE_SIZE or archive["archive_md5"] != PINNED_ARCHIVE_MD5:
        raise ValueError("runtime archive provenance differs from pinned publisher metadata")
    if archive["member"] != PINNED_CHECKPOINT_MEMBER or archive["member_size"] != PINNED_CHECKPOINT_SIZE:
        raise ValueError("runtime archive provenance differs from pinned checkpoint member")
    _require_hex_digest(archive["archive_sha256"], 64, "archive SHA-256")
    _require_hex_digest(archive["member_crc32"], 8, "checkpoint CRC32")
    _require_hex_digest(archive["checkpoint_sha256"], 64, "published checkpoint SHA-256")
    return archive


def _validate_sanitization_provenance(
    value: object,
    files: dict[str, str],
) -> dict[str, object]:
    sanitization = _require_object_keys(
        value,
        {"source_sha256", "destination_sha256", "state_dict_sha256"},
        "runtime checkpoint sanitization provenance",
    )
    for key in ("source_sha256", "destination_sha256", "state_dict_sha256"):
        sanitization[key] = _require_hex_digest(sanitization[key], 64, key)
    if sanitization["destination_sha256"] != files.get(PINNED_SANITIZED_CHECKPOINT_NAME):
        raise ValueError("runtime checkpoint file hash differs from sanitization provenance")
    return sanitization


def _is_safe_manifest_path(value: str) -> bool:
    if not value or "\\" in value:
        return False
    path = PurePosixPath(value)
    return (
        not path.is_absolute()
        and path.as_posix() == value
        and value != "provenance.json"
        and all(part not in {"", ".", ".."} for part in path.parts)
    )


def _require_object_keys(value: object, keys: set[str], label: str) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != keys:
        observed = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise ValueError(f"{label} schema differs: expected={sorted(keys)}, observed={observed}")
    return value


def _require_hex_digest(value: object, length: int, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is None:
        raise ValueError(f"{label} must be a lowercase {length}-digit hexadecimal value")
    return value


def _validate_replacement_provenance(value: object, files: dict[str, str]) -> None:
    if not isinstance(value, list) or len(value) != len(_TEXT_REPLACEMENTS):
        raise ValueError("runtime text-replacement provenance has unexpected length")
    for raw_record, (replacement_id, relative_path, _, _) in zip(value, _TEXT_REPLACEMENTS, strict=True):
        record = _require_object_keys(
            raw_record,
            {"replacement_id", "path", "count", "source_sha256", "staged_sha256"},
            "runtime text-replacement record",
        )
        expected_path = f"source/{relative_path.as_posix()}"
        if (
            record["replacement_id"] != replacement_id
            or record["path"] != expected_path
            or not isinstance(record["count"], int)
            or isinstance(record["count"], bool)
            or record["count"] != 1
        ):
            raise ValueError(f"runtime text-replacement disposition differs for {replacement_id}")
        _require_hex_digest(record["source_sha256"], 64, f"source SHA-256 for {replacement_id}")
        staged_sha256 = _require_hex_digest(
            record["staged_sha256"],
            64,
            f"staged SHA-256 for {replacement_id}",
        )
        if staged_sha256 != files.get(expected_path):
            raise ValueError(f"runtime staged replacement hash differs for {replacement_id}")


def _validate_finding_provenance(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list) or len(value) != 1:
        raise ValueError("runtime allowed-finding provenance must contain exactly one record")
    record = _require_object_keys(
        value[0],
        {"category", "path", "line", "evidence"},
        "runtime allowed-finding record",
    )
    if (
        record["category"] != "destructive-filesystem"
        or record["path"] != "source/denovo/model.py"
        or record["evidence"] != "os.remove(file)"
        or not isinstance(record["line"], int)
        or isinstance(record["line"], bool)
        or record["line"] < 1
    ):
        raise ValueError("runtime allowed-finding disposition differs from reviewed cleanup")
    return [record]


def _validate_runtime_config(config_path: Path) -> None:
    lines = config_path.read_text(encoding="utf-8").splitlines()
    decoding_lines = [line for line in lines if re.match(r"^\s*decoding\s*:", line)]
    greedy = re.compile(r"^\s*decoding\s*:\s*(?P<quote>['\"]?)greedy(?P=quote)\s*(?:#.*)?$")
    if len(decoding_lines) != 1 or greedy.fullmatch(decoding_lines[0]) is None:
        raise ValueError("runtime config must select exactly one greedy decoding setting")
    worker_lines = [line for line in lines if re.match(r"^\s*n_workers\s*:", line)]
    worker_zero = re.compile(r"^\s*n_workers\s*:\s*0\s*(?:#.*)?$")
    if len(worker_lines) != 1 or worker_zero.fullmatch(worker_lines[0]) is None:
        raise ValueError("runtime config must select exactly one n_workers: 0 setting")


def _require_clean_runtime(
    findings: list[AuditFinding],
    runtime_source: Path,
) -> list[dict[str, object]]:
    allowed: list[AuditFinding] = []
    rejected: list[AuditFinding] = []
    for finding in findings:
        relative_path = finding.path.relative_to(runtime_source).as_posix()
        if (
            finding.category == "destructive-filesystem"
            and relative_path == "denovo/model.py"
            and finding.evidence == "os.remove(file)"
        ):
            allowed.append(finding)
        else:
            rejected.append(finding)

    if rejected:
        details = ", ".join(
            f"{finding.category}:{finding.path.relative_to(runtime_source)}:{finding.line}" for finding in rejected
        )
        raise ValueError(f"runtime audit finding(s): {details}")
    if len(allowed) != 1:
        raise ValueError(
            "runtime must contain exactly one reviewed os.remove(file) cleanup in denovo/model.py; "
            f"observed {len(allowed)}"
        )
    return [
        {
            "category": finding.category,
            "path": f"source/{finding.path.relative_to(runtime_source).as_posix()}",
            "line": finding.line,
            "evidence": finding.evidence,
        }
        for finding in allowed
    ]


def _require_regular_directory(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"{label} is not a regular directory: {path}")


def _require_regular_file(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} is not a regular file: {path}")


def _copy_runtime_source(source_root: Path, runtime_source: Path) -> list[dict[str, object]]:
    for relative_path in (*REQUIRED_RUNTIME_FILES, *RUNTIME_DIRS):
        source = source_root / relative_path
        expected_kind = "directory" if relative_path in RUNTIME_DIRS else "file"
        if source.is_symlink() or not source.exists():
            raise ValueError(f"missing required runtime {expected_kind}: {relative_path}")
        if expected_kind == "directory" and not source.is_dir():
            raise ValueError(f"missing required runtime directory: {relative_path}")
        if expected_kind == "file" and not source.is_file():
            raise ValueError(f"missing required runtime file: {relative_path}")

    for filename in RUNTIME_FILES:
        source = source_root / filename
        if source.is_symlink():
            raise ValueError(f"runtime source member is a symlink: {source}")
        if not source.exists():
            continue
        _require_regular_file(source, "runtime source member")
        shutil.copyfile(source, runtime_source / filename)

    config_path = runtime_source / "config.yaml"
    if not config_path.is_file():
        raise ValueError("runtime source is missing config.yaml")
    _replace_worker_setting(config_path)
    _validate_runtime_config(config_path)

    for dirname in RUNTIME_DIRS:
        source_directory = source_root / dirname
        _require_regular_directory(source_directory, "runtime source directory")
        destination_directory = runtime_source / dirname
        destination_directory.mkdir()
        _copy_python_tree(source_directory, destination_directory)
    return _apply_runtime_text_replacements(runtime_source)


def _copy_python_tree(source: Path, destination: Path) -> None:
    for member, mode in _walk_tree(
        source,
        excluded_directory_names=EXCLUDED_RUNTIME_DIRECTORIES,
        exclude_hidden_directories=True,
    ):
        if stat.S_ISLNK(mode):
            raise ValueError(f"runtime source member is a symlink: {member}")
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"runtime source file is not regular: {member}")
        if member.suffix != ".py":
            continue
        destination_file = destination / member.relative_to(source)
        destination_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(member, destination_file)


def _apply_runtime_text_replacements(runtime_source: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for replacement_id, relative_path, old_text, new_text in _TEXT_REPLACEMENTS:
        path = runtime_source.joinpath(*relative_path.parts)
        _require_regular_file(path, "runtime text-replacement target")
        text = path.read_text(encoding="utf-8")
        count = text.count(old_text)
        if count != 1:
            raise ValueError(f"expected runtime text replacement {replacement_id!r} exactly once; observed {count}")
        source_sha256 = hashlib.sha256(text.encode()).hexdigest()
        replaced = text.replace(old_text, new_text)
        path.write_text(replaced, encoding="utf-8", newline="")
        records.append(
            {
                "replacement_id": replacement_id,
                "path": f"source/{relative_path.as_posix()}",
                "count": 1,
                "source_sha256": source_sha256,
                "staged_sha256": hashlib.sha256(replaced.encode()).hexdigest(),
            }
        )
    return records


def _hash_regular_tree(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for path, mode in _walk_tree(root):
        if stat.S_ISLNK(mode):
            raise ValueError(f"symlink encountered while hashing runtime: {path}")
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"special file encountered while hashing runtime: {path}")
        files[path.relative_to(root).as_posix()] = _sha256_file(path)
    return dict(sorted(files.items()))


def _replace_worker_setting(config_path: Path) -> None:
    lines = config_path.read_text(encoding="utf-8").splitlines(keepends=True)
    matches = [index for index, line in enumerate(lines) if line.rstrip("\r\n") == "n_workers: 2"]
    if len(matches) != 1:
        raise ValueError(f"config.yaml must contain exactly one n_workers: 2 line; observed {len(matches)}")

    index = matches[0]
    ending = "\r\n" if lines[index].endswith("\r\n") else "\n" if lines[index].endswith("\n") else ""
    lines[index] = f"n_workers: 0{ending}"
    config_path.write_text("".join(lines), encoding="utf-8", newline="")


def _read_source_commit(source_root: Path) -> str | None:
    git_directory = source_root / ".git"
    if git_directory.is_symlink() or not git_directory.is_dir():
        return None
    head_path = git_directory / "HEAD"
    if head_path.is_symlink() or not head_path.is_file():
        return None
    head = head_path.read_text(encoding="ascii").strip()
    return _resolve_git_head(git_directory, head)


def _resolve_git_head(git_directory: Path, head: str) -> str | None:
    if re.fullmatch(r"[0-9a-fA-F]{40}", head):
        return head.lower()
    if not head.startswith("ref: "):
        return None

    reference = PurePosixPath(head.removeprefix("ref: "))
    if reference.is_absolute() or ".." in reference.parts:
        return None
    reference_path = git_directory.joinpath(*reference.parts)
    loose_commit = _read_commit_hash(reference_path)
    if loose_commit is not None:
        return loose_commit
    return _read_packed_commit(git_directory, reference.as_posix())


def _read_commit_hash(path: Path) -> str | None:
    if path.is_symlink() or not path.is_file():
        return None
    value = path.read_text(encoding="ascii").strip()
    return value.lower() if re.fullmatch(r"[0-9a-fA-F]{40}", value) else None


def _read_packed_commit(git_directory: Path, reference_name: str) -> str | None:
    packed_refs = git_directory / "packed-refs"
    if packed_refs.is_symlink() or not packed_refs.is_file():
        return None
    for line in packed_refs.read_text(encoding="ascii").splitlines():
        if line.startswith(("#", "^")):
            continue
        fields = line.split(" ", maxsplit=1)
        if len(fields) == 2 and fields[1] == reference_name and re.fullmatch(r"[0-9a-fA-F]{40}", fields[0]):
            return fields[0].lower()
    return None


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(path)
    except BaseException:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def validate_checkpoint_value(value: object, path: str = "root") -> None:
    """Validate a checkpoint graph as tensors and primitive containers only.

    Parameters
    ----------
    value : object
        Safely loaded checkpoint value to inspect recursively.
    path : str, default="root"
        Human-readable location used in validation errors.

    Raises
    ------
    ValueError
        If a mapping key is not a string or a value is outside the primitive,
        tensor, list, tuple, and dictionary allowlist.
    """
    if isinstance(value, (*SAFE_SCALARS, torch.Tensor)):
        return
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError(  # noqa: TRY004
                    f"unsupported checkpoint key at {path}: {type(key).__name__}"
                )
            validate_checkpoint_value(child, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            validate_checkpoint_value(child, f"{path}[{index}]")
        return
    raise ValueError(f"unsupported checkpoint value at {path}: {type(value).__name__}")


def state_dict_digest(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Hash tensor keys, dtypes, shapes, and contiguous CPU bytes.

    Parameters
    ----------
    state_dict : collections.abc.Mapping[str, torch.Tensor]
        Non-empty model state mapping.

    Returns
    -------
    str
        Deterministic SHA-256 hexadecimal digest independent of mapping order
        and tensor memory layout.

    Raises
    ------
    ValueError
        If the mapping is empty, a key is not a string, or a value is not a
        supported dense tensor.
    """
    _validate_state_dict(state_dict)
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key]
        components = (
            key.encode("utf-8"),
            str(tensor.dtype).encode("ascii"),
            json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"),
            _tensor_bytes(tensor),
        )
        for component in components:
            digest.update(len(component).to_bytes(8, byteorder="big"))
            digest.update(component)
    return digest.hexdigest()


def _validate_state_dict(state_dict: object) -> None:
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ValueError("checkpoint must contain a non-empty state_dict")
    if not all(isinstance(key, str) for key in state_dict):
        raise ValueError("checkpoint state_dict must be string-keyed")
    if not all(isinstance(tensor, torch.Tensor) for tensor in state_dict.values()):
        raise ValueError("checkpoint state_dict must contain tensors only")
    for key, tensor in state_dict.items():
        if tensor.layout != torch.strided or tensor.is_quantized or tensor.device.type == "meta":
            raise ValueError(f"unsupported tensor layout in state_dict at {key}")


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    contiguous = tensor.detach().resolve_conj().resolve_neg().cpu().contiguous()
    return contiguous.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")


def sanitize_checkpoint(source: Path, destination: Path) -> dict[str, object]:
    """Safely load, validate, rewrite, and round-trip a Torch checkpoint.

    Parameters
    ----------
    source : pathlib.Path
        Untrusted published checkpoint scanned before loading.
    destination : pathlib.Path
        Atomic output path for the tensor-and-primitive-only checkpoint.

    Returns
    -------
    dict[str, object]
        Source, destination, and deterministic state-dictionary SHA-256 hashes.

    Raises
    ------
    ValueError
        If globals, values, state dictionary contents, or round-trip tensors
        violate the safe checkpoint contract.
    """
    _require_regular_file(source, "checkpoint source")
    if source.resolve() == destination.resolve():
        raise ValueError("checkpoint source and destination must differ")

    source_sha256 = _sha256_file(source)
    _require_safe_checkpoint_globals(source, context="")
    payload, state_dict = _load_checkpoint_payload(source, root_label="checkpoint")
    original_digest = state_dict_digest(state_dict)

    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(payload, temporary_path)
        _require_safe_checkpoint_globals(temporary_path, context=" after sanitization")
        _, observed_state_dict = _load_checkpoint_payload(
            temporary_path,
            root_label="sanitized checkpoint",
        )
        _require_equal_state_dicts(state_dict, observed_state_dict)
        observed_digest = state_dict_digest(observed_state_dict)
        _require_matching_digest(original_digest, observed_digest)

        destination_sha256 = _sha256_file(temporary_path)
        temporary_path.replace(destination)
    except BaseException:
        if temporary_path.exists():
            temporary_path.unlink()
        raise

    return {
        "source_sha256": source_sha256,
        "destination_sha256": destination_sha256,
        "state_dict_sha256": original_digest,
    }


def _require_safe_checkpoint_globals(path: Path, *, context: str) -> None:
    torch.serialization.clear_safe_globals()
    if torch.serialization.get_safe_globals():
        raise RuntimeError("failed to clear Torch checkpoint safe globals")
    unsafe_globals = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    if unsafe_globals:
        raise ValueError(f"unsafe checkpoint globals{context}: {sorted(unsafe_globals)}")


def _load_checkpoint_payload(
    path: Path,
    *,
    root_label: str,
) -> tuple[dict[str, object], Mapping[str, torch.Tensor]]:
    torch.serialization.clear_safe_globals()
    if torch.serialization.get_safe_globals():
        raise RuntimeError("failed to clear Torch checkpoint safe globals")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"{root_label} root must be a dictionary")  # noqa: TRY004
    state_dict = payload.get("state_dict")
    _validate_state_dict(state_dict)
    validate_checkpoint_value(payload)
    return payload, state_dict


def _require_matching_digest(expected: str, observed: str) -> None:
    if observed != expected:
        raise ValueError("sanitized checkpoint state_dict digest mismatch")


def _require_equal_state_dicts(
    expected: Mapping[str, torch.Tensor],
    observed: Mapping[str, torch.Tensor],
) -> None:
    if set(expected) != set(observed):
        raise ValueError("sanitized checkpoint state_dict key mismatch")
    for key in sorted(expected):
        expected_tensor = expected[key]
        observed_tensor = observed[key]
        if expected_tensor.dtype != observed_tensor.dtype:
            raise ValueError(f"sanitized checkpoint tensor dtype mismatch at {key}")
        if expected_tensor.shape != observed_tensor.shape:
            raise ValueError(f"sanitized checkpoint tensor shape mismatch at {key}")
        if _tensor_bytes(expected_tensor) != _tensor_bytes(observed_tensor):
            raise ValueError(f"sanitized checkpoint tensor value mismatch at {key}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(READ_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


@app.command("scan-source")
def scan_source_command(
    source_root: Path,
    output: Path = typer.Option(..., "--output"),
) -> None:
    """Audit a quarantined source tree without executing it.

    Parameters
    ----------
    source_root : pathlib.Path
        Quarantined upstream checkout to scan.
    output : pathlib.Path
        Atomic JSON finding-record destination.
    """
    findings = scan_tree(source_root, runtime=False)
    records = [
        {
            "category": finding.category,
            "path": finding.path.relative_to(source_root).as_posix(),
            "line": finding.line,
            "evidence": finding.evidence,
        }
        for finding in findings
    ]
    _atomic_write_json(output, records)
    typer.echo(len(records))


@app.command("prepare")
def prepare_command(source_root: Path, archive_path: Path, runtime_root: Path) -> None:
    """Prepare an atomic runtime from pinned quarantined inputs.

    Parameters
    ----------
    source_root : pathlib.Path
        Quarantined checkout at the pinned commit.
    archive_path : pathlib.Path
        Published checkpoint archive.
    runtime_root : pathlib.Path
        New runtime directory to publish.
    """
    manifest = prepare_runtime(source_root, archive_path, runtime_root)
    typer.echo(json.dumps(manifest, sort_keys=True))


@app.command("verify-runtime")
def verify_runtime_command(runtime_root: Path) -> None:
    """Verify a prepared runtime before upstream model execution.

    Parameters
    ----------
    runtime_root : pathlib.Path
        Prepared runtime directory to verify.
    """
    result = verify_runtime(runtime_root)
    typer.echo(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    app()
