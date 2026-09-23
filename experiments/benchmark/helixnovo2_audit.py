"""Audit and sanitize untrusted pi-HelixNovo2 benchmark artifacts."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import torch
import typer

ARCHIVE_PREFIX = "Evaluation_on_MassIVE-KB_dataset/"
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
    """Inspect the archive safely and atomically stream the selected checkpoint.

    Parameters
    ----------
    archive_path : pathlib.Path
        Published ``Evaluation_on_MassIVE-KB_dataset.zip`` artifact.
    destination : pathlib.Path
        Atomic destination for the untrusted checkpoint bytes.

    Returns
    -------
    dict[str, object]
        Archive path and selected checkpoint member and size.

    Raises
    ------
    ValueError
        If archive inventory or streamed checkpoint structure is unsafe.
    """
    if archive_path.resolve() == destination.resolve():
        raise ValueError("archive and checkpoint destination must differ")
    _require_regular_file(archive_path, "archive")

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
        _stream_zip_member_atomic(archive, checkpoint_info, destination)

    return {
        "archive_path": str(archive_path.resolve()),
        "archive_size": archive_path.stat().st_size,
        "member": checkpoint_info.orig_filename,
        "member_size": checkpoint_info.file_size,
    }


def _stream_zip_member_atomic(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    destination: Path,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary_path = Path(temporary_name)
    observed_size = 0
    try:
        with archive.open(info, mode="r") as source, os.fdopen(file_descriptor, "wb") as output:
            while chunk := source.read(READ_CHUNK_SIZE):
                observed_size += len(chunk)
                _validate_zip_stream_progress(observed_size, info.file_size)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        _validate_zip_stream_completion(observed_size, info.file_size)
        temporary_path.replace(destination)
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
) -> None:
    if observed_size != expected_size:
        raise ValueError(f"checkpoint stream size mismatch: expected {expected_size}, observed {observed_size}")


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
        Archive extraction record produced by
        :func:`extract_pinned_checkpoint`.
    sanitization_manifest : collections.abc.Mapping[str, object], optional
        Checkpoint rewrite record produced by :func:`sanitize_checkpoint`.

    Returns
    -------
    dict[str, object]
        Producer manifest containing source commit and runtime paths.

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

        manifest = {
            "schema_version": 2,
            "source_commit": _read_source_commit(source_root),
            "archive": None if archive_manifest is None else dict(archive_manifest),
            "checkpoint_sanitization": (None if sanitization_manifest is None else dict(sanitization_manifest)),
            "source_path": str(source_root.resolve()),
            "checkpoint": checkpoint.name,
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
    """Build a sanitized runtime from the selected source and archive.

    Parameters
    ----------
    source_root : pathlib.Path
        Quarantined upstream checkout at :data:`PINNED_SOURCE_COMMIT`.
    archive_path : pathlib.Path
        Published checkpoint archive.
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
        load_runtime(prepared_runtime)
        if os.path.lexists(runtime_root):
            raise FileExistsError(f"runtime root already exists: {runtime_root}")
        prepared_runtime.replace(runtime_root)
        return manifest
    finally:
        if workspace.exists():
            shutil.rmtree(workspace)


def load_runtime(runtime_root: Path) -> dict[str, object]:
    """Load a staged runtime record and check required paths and decoder config.

    Preparation performs source review and safe checkpoint sanitization. Loading
    this record does not authenticate or recursively inventory runtime bytes.
    """
    _require_regular_directory(runtime_root, "runtime root")
    runtime_source = runtime_root / "source"
    _require_regular_directory(runtime_source, "runtime source")
    for name in REQUIRED_RUNTIME_FILES:
        _require_regular_file(runtime_source / name, "required runtime file")
    for name in RUNTIME_DIRS:
        _require_regular_directory(runtime_source / name, "required runtime directory")
    provenance = _load_json_object(runtime_root / "provenance.json", "runtime provenance")
    if provenance.get("schema_version") != 2:
        raise ValueError("unsupported runtime provenance schema")
    if provenance.get("checkpoint") != PINNED_SANITIZED_CHECKPOINT_NAME:
        raise ValueError("runtime record selects an unexpected checkpoint")
    _require_regular_file(runtime_root / PINNED_SANITIZED_CHECKPOINT_NAME, "runtime checkpoint")
    checkpoint = runtime_root / PINNED_SANITIZED_CHECKPOINT_NAME
    _require_safe_checkpoint_globals(checkpoint, context=" before native loading")
    _load_checkpoint_payload(checkpoint, root_label="sanitized checkpoint")
    _validate_runtime_config(runtime_source / "config.yaml")
    return provenance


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
        replaced = text.replace(old_text, new_text)
        path.write_text(replaced, encoding="utf-8", newline="")
        records.append(
            {
                "replacement_id": replacement_id,
                "path": f"source/{relative_path.as_posix()}",
                "count": 1,
            }
        )
    return records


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
        Source and destination paths and state-dictionary tensor count.

    Raises
    ------
    ValueError
        If globals, values, state dictionary contents, or round-trip tensors
        violate the safe checkpoint contract.
    """
    _require_regular_file(source, "checkpoint source")
    if source.resolve() == destination.resolve():
        raise ValueError("checkpoint source and destination must differ")

    _require_safe_checkpoint_globals(source, context="")
    payload, state_dict = _load_checkpoint_payload(source, root_label="checkpoint")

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
        temporary_path.replace(destination)
    except BaseException:
        if temporary_path.exists():
            temporary_path.unlink()
        raise

    return {
        "source": str(source.resolve()),
        "destination": str(destination.resolve()),
        "state_dict_tensors": len(state_dict),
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


@app.command("load-runtime")
def load_runtime_command(runtime_root: Path) -> None:
    """Load a prepared runtime record and check native configuration.

    Parameters
    ----------
    runtime_root : pathlib.Path
        Prepared runtime directory to load.
    """
    result = load_runtime(runtime_root)
    typer.echo(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    app()
