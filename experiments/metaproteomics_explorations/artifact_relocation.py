"""Explicit, offline relocation of generated artifacts; never infer scientific completion.

Run make-plan, inventory, verify-copy, rebind (preview, then --apply), finalize.
The caller copies with rsync -aH (never -L) between inventory and verify-copy.
All writers must remain stopped through finalization. Historical contracts can be
classified explicitly with repository-relative globs in plan['historical']; their
bytes are retained, not made resumable. Unresolved operational contracts block
commit and deletion. Original manifests and the identity ledger are immutable.
"""

import contextlib
import fcntl
import fnmatch
import hashlib
import json
import os
import shlex
import shutil
import sqlite3
import stat
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import typer

from experiments.metaproteomics_explorations.artifact_paths import (
    CACHE_ROOT,
    FIGURE_SUMMARY,
    LOG_ROOT,
    OUTPUT_ROOT,
    SHARED_ROOT,
    TMP_ROOT,
)

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
REPO = Path(__file__).resolve().parents[2]
PROVENANCE = SHARED_ROOT / "provenance/storage_migration_20260927"
DEFAULT_STATE = PROVENANCE / "artifacts"
IDENTITY_KEYS = ("sha256", "size", "mtime_ns")
SOURCE_SUFFIXES = {".py", ".cpp", ".sh", ".sbatch"}
CONFIG_SUFFIXES = {
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".params",
    ".workflow",
    ".fp-manifest",
    ".txt",
}
HISTORY_SUFFIXES = {
    ".log",
    ".out",
    ".err",
    ".xml",
    ".pepXML",
    ".mzML",
    ".sh",
    ".sbatch",
    ".py",
    ".cpp",
    ".workflow",
    ".params",
    ".fp-manifest",
}
HISTORY_KEYS = {"command", "commands", "argv", "submitted_command", "sbatch_command", "stdout", "stderr", "traceback"}
SQL_METADATA_TABLES = {
    "evidence_files",
    "files",
    "metadata",
    "meta",
    "provenance",
    "configuration",
    "config",
    "settings",
}
PATH_COLUMNS = {"path", "file", "filename", "root", "directory", "source_path", "output_path", "input_path"}


class RelocationError(RuntimeError):
    """A safety invariant prevents the next migration stage."""


def _require(condition: object, message: str) -> None:
    if not condition:
        raise RelocationError(message)


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def _encoded(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _save(path: Path, value: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with path.open("xb") as stream:
            stream.write(_encoded(value))
            stream.flush()
            os.fsync(stream.fileno())
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(_encoded(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _absolute(path: str | Path, base: Path) -> Path:
    path = Path(path)
    return Path(os.path.abspath(path if path.is_absolute() else base / path))


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def file_identity(path: Path) -> dict:
    """Hash an artifact without dereferencing its final symlink.

    Parameters
    ----------
    path
        File, symlink, or offline Unix socket to identify.

    Returns
    -------
    dict
        Stable content or link identity plus source metadata.
    """
    before = path.lstat()
    if stat.S_ISLNK(before.st_mode):
        result = {
            "kind": "symlink",
            "target": os.readlink(path),
            "size": before.st_size,
            "mtime_ns": before.st_mtime_ns,
        }
    elif stat.S_ISSOCK(before.st_mode):
        # Offline Unix sockets have no readable payload. Preserve their node
        # type/permissions/timestamps without opening or connecting to them.
        result = {
            "kind": "socket",
            "mode": stat.S_IMODE(before.st_mode),
            "size": before.st_size,
            "mtime_ns": before.st_mtime_ns,
        }
    elif stat.S_ISREG(before.st_mode):
        digest = hashlib.sha256()
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as stream:
            opened = os.fstat(stream.fileno())
            _require((before.st_dev, before.st_ino) == (opened.st_dev, opened.st_ino), f"Changed source: {path}")
            while block := stream.read(8 * 1024 * 1024):
                digest.update(block)
            after = os.fstat(stream.fileno())
        _require(
            (opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns)
            == (after.st_size, after.st_mtime_ns, after.st_ctime_ns),
            f"Changed source: {path}",
        )
        result = {"kind": "file", "sha256": digest.hexdigest(), "size": before.st_size, "mtime_ns": before.st_mtime_ns}
    else:
        raise RelocationError(f"Unsupported special file (FIFO/device): {path}")
    after = path.lstat()
    _require(
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
        f"Changed source: {path}",
    )
    return result


def _same_bytes(left: dict, right: dict) -> bool:
    return left["kind"] == right["kind"] and all(
        left.get(k) == right.get(k) for k in ("sha256", "size", "target", "mode")
    )


def _bound(record: dict, actual: dict) -> bool:
    return (
        "sha256" in record
        and actual.get("kind", "file") == "file"
        and all(record[k] == actual.get(k) for k in IDENTITY_KEYS if k in record)
    )


def _excluded(relative: Path) -> bool:
    parts = relative.parts
    if not parts or parts[0] != "outputs":
        return False
    return (len(parts) == 2 and relative.suffix in SOURCE_SUFFIXES) or (
        len(parts) > 1 and (parts[1] == "metaproteomics_rollback_code" or parts[1].startswith("entrapment_rebase"))
    )


def _safe_parent(path: Path, root: Path) -> None:
    _require(_inside(path, root) and path != root, f"Destination outside approved root: {path}")
    for parent in (path.parent, *path.parent.parents):
        if parent == root:
            break
        _require(not parent.is_symlink(), f"Destination parent is a symlink: {parent}")


def default_plan(repo: Path) -> dict:
    """Create the explicit approved-source relocation plan.

    Parameters
    ----------
    repo
        Repository containing the generated artifacts.

    Returns
    -------
    dict
        Versioned plan suitable for review and ``inventory``.
    """
    repo = repo.resolve()
    mappings = [{"source": "outputs", "destination": str(OUTPUT_ROOT)}]
    if (repo / "outputs/anchor_mapping_full/figure/summary").exists():
        mappings.append({"source": "outputs/anchor_mapping_full/figure/summary", "destination": str(FIGURE_SUMMARY)})
    if (repo / "logs").is_dir():
        mappings.extend(
            {"source": str(p.relative_to(repo)), "destination": str(LOG_ROOT / p.name)}
            for p in sorted((repo / "logs").glob("mp_*"))
        )
    launcher_logs = repo / "experiments/metaproteomics_explorations/slurm/logs"
    if launcher_logs.is_dir():
        mappings.extend(
            {"source": str(p.relative_to(repo)), "destination": str(LOG_ROOT / "slurm" / p.name)}
            for p in sorted(launcher_logs.glob("mp_*"))
        )
    return {
        "version": 1,
        "repo_root": str(repo),
        "repo_aliases": [],
        "writers_stopped": True,
        "mappings": mappings,
        "historical": [],
    }


class Plan:
    """Validated path translation and classification policy."""

    def __init__(self, value: dict):
        _require(
            value.get("version") == 1 and value.get("writers_stopped") is True,
            "Plan version 1 and writers_stopped=true are required",
        )
        self.value = value
        self.repo = Path(value["repo_root"]).resolve()
        self.shared = SHARED_ROOT.resolve()
        self.aliases = [self.repo]
        for alias_value in value.get("repo_aliases", []):
            alias = _absolute(alias_value, self.repo)
            _require(alias.resolve() == self.repo, f"Unverified repository alias: {alias}")
            self.aliases.append(alias)
        self.roots = []
        for mapping in value["mappings"]:
            source = _absolute(mapping["source"], self.repo)
            _require(_inside(source, self.repo), f"Source outside repository: {source}")
            relative = source.relative_to(self.repo)
            launcher_logs = Path("experiments/metaproteomics_explorations/slurm/logs")
            launcher_log = (
                _inside(relative, launcher_logs)
                and relative != launcher_logs
                and relative.relative_to(launcher_logs).parts[0].startswith("mp_")
            )
            _require(
                relative.parts
                and (
                    relative.parts[0] == "outputs"
                    or launcher_log
                    or (
                        len(relative.parts) >= 2 and relative.parts[0] == "logs" and relative.parts[1].startswith("mp_")
                    )
                ),
                f"Unapproved source: {source}",
            )
            _require(not _excluded(relative), f"Source backup/executable excluded: {source}")
            destination = _absolute(mapping["destination"], self.shared)
            # Resolve the pool alias, but never an artifact-level symlink.
            if _inside(destination, SHARED_ROOT):
                destination = self.shared / destination.relative_to(SHARED_ROOT)
            _safe_parent(destination, self.shared)
            allowed = [p.resolve() for p in (OUTPUT_ROOT, LOG_ROOT, CACHE_ROOT, TMP_ROOT, FIGURE_SUMMARY)]
            _require(any(_inside(destination, root) for root in allowed), f"Unapproved destination: {destination}")
            if _inside(destination, FIGURE_SUMMARY.resolve()):
                _require(
                    relative == Path("outputs/anchor_mapping_full/figure/summary")
                    and destination == FIGURE_SUMMARY.resolve(),
                    "Only the verified duplicate Fig5 directory may map to canonical summary",
                )
            _require(source != destination and not _inside(destination, self.repo), "Source and destination overlap")
            self.roots.append((source, destination))
        _require(len({source for source, _ in self.roots}) == len(self.roots), "Duplicate source mappings")
        self.roots.sort(key=lambda pair: len(pair[0].parts), reverse=True)
        self.historical = value.get("historical", [])
        _require(
            all(isinstance(pattern, str) for pattern in self.historical),
            "historical must contain repository-relative globs",
        )

    def old_path(self, text: str) -> Path | None:
        if "\n" in text or "\x00" in text:
            return None
        if text.startswith(("/", "outputs/", "logs/", "experiments/", "./outputs/", "./logs/", "./experiments/")):
            path = _absolute(text, self.repo)
            for alias in self.aliases:
                if _inside(path, alias):
                    return self.repo / path.relative_to(alias)
        return None

    def translate(self, text: str) -> str:
        path = self.old_path(text)
        if path is None or _excluded(path.relative_to(self.repo)):
            return text
        for source, destination in self.roots:
            if _inside(path, source):
                return str(destination / path.relative_to(source))
        return text

    def history(self, path: Path) -> bool:
        return any(fnmatch.fnmatchcase(str(path.relative_to(self.repo)), pattern) for pattern in self.historical)

    def walk(self) -> Iterator[tuple[Path, str]]:
        seen = set()
        for root, _ in reversed(self.roots):
            _require(root.exists() or root.is_symlink(), f"Missing source: {root}")
            pending = [root]
            while pending:
                path = pending.pop()
                if path in seen or _excluded(path.relative_to(self.repo)):
                    continue
                seen.add(path)
                _require(
                    not any(p.is_symlink() for p in path.parents if _inside(p, self.repo) and p != self.repo),
                    f"Source traverses symlink: {path}",
                )
                if path.is_dir() and not path.is_symlink():
                    pending.extend(sorted(path.iterdir(), reverse=True))
                    yield path, "directory"
                else:
                    yield path, "entry"


@contextlib.contextmanager
def _locked(state: Path) -> Iterator[None]:
    _require(_inside(state.resolve(), PROVENANCE.resolve()), f"State must be within {PROVENANCE}")
    state.mkdir(parents=True, exist_ok=True)
    with (state / ".lock").open("a") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _load(state: Path) -> tuple[Plan, dict]:
    ledger = _json(state / "ORIGINALS.json")
    plan = Plan(_json(state / "PLAN.json"))
    _require(
        _digest(plan.value) == ledger["plan_sha256"], "Plan changed after inventory; create a fresh state directory"
    )
    policy_path = state / "HISTORY_POLICY.json"
    if policy_path.exists():
        policy = _json(policy_path)
        _require(policy["ledger_sha256"] == _digest(ledger), "Historical classification belongs to another inventory")
        plan.historical = [*plan.historical, *policy["patterns"]]
    return plan, ledger


def inventory_artifacts(plan_value: dict, state: Path) -> dict:
    """Seal identities and immutable backups before any operational edit.

    Parameters
    ----------
    plan_value
        Reviewed version-one relocation plan.
    state
        Fresh provenance state directory.

    Returns
    -------
    dict
        Inventoried counts and ledger location.
    """
    plan = Plan(plan_value)
    with _locked(state):
        _require(not (state / "ORIGINALS.json").exists(), "Inventory already exists; never overwrite it")
        _require(not (state / "PLAN.json").exists(), "Incomplete inventory: use a fresh state directory")
        snapshot = PROVENANCE / "SOURCE_SNAPSHOT.json"
        _require(snapshot.is_file(), f"Missing pinned producer snapshot: {snapshot}")
        snapshots = _json(snapshot)
        for record in snapshots.values():
            saved = Path(record["path"])
            _require(_inside(saved.resolve(), PROVENANCE.resolve()), f"Snapshot outside provenance: {saved}")
            _require(_bound(record, file_identity(saved)), f"Changed source snapshot: {saved}")
        _save(state / "PLAN.json", plan.value, exclusive=True)
        _save(state / "SOURCE_SNAPSHOT.json", snapshots, exclusive=True)
        entries, directories, destinations = [], [], set()
        for source, kind in plan.walk():
            destination = Path(plan.translate(str(source)))
            _safe_parent(destination, plan.shared)
            if kind == "directory":
                _require(not destination.is_symlink(), f"Destination directory symlink: {destination}")
                directories.append({"source": str(source), "destination": str(destination)})
                continue
            _require(destination not in destinations, f"Destination collision: {destination}")
            destinations.add(destination)
            original = file_identity(source)
            entry = {
                "source": str(source),
                "destination": str(destination),
                "original": original,
                "historical": plan.history(source) or source.suffix in HISTORY_SUFFIXES or original["kind"] == "socket",
            }
            if original["kind"] == "file" and source.suffix in CONFIG_SUFFIXES | SOURCE_SUFFIXES:
                backup = state / "originals" / source.relative_to(plan.repo)
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, backup, follow_symlinks=False)
                _require(file_identity(backup) == original, f"Changed source during backup: {source}")
                entry["backup"] = str(backup)
            entries.append(entry)
        ledger = {
            "version": 1,
            "plan_sha256": _digest(plan.value),
            "source_snapshot_sha256": _digest(snapshots),
            "entries": entries,
            "directories": directories,
        }
        _save(state / "ORIGINALS.json", ledger, exclusive=True)
        return {
            "files": len(entries),
            "bytes": sum(e["original"]["size"] for e in entries),
            "ledger": str(state / "ORIGINALS.json"),
        }


def classify_history(state: Path, patterns: list[str], reason: str) -> dict:
    """Add auditable history-only classifications without rehashing.

    Parameters
    ----------
    state
        Existing sealed migration state.
    patterns
        Repository-relative file globs to archive.
    reason
        Human-readable reason those contracts are not resumable.

    Returns
    -------
    dict
        Number selected and policy path.
    """
    _require(bool(reason.strip()), "A reason for invalidating operational/resume contracts is required")
    _require(
        patterns and all(isinstance(p, str) and not p.startswith("/") for p in patterns),
        "Use repository-relative historical globs",
    )
    with _locked(state):
        plan, ledger = _load(state)
        _require(not (state / "COMMITTING.json").exists(), "Cannot change classification after commit starts")
        path = state / "HISTORY_POLICY.json"
        policy = _json(path) if path.exists() else {"ledger_sha256": _digest(ledger), "patterns": [], "decisions": []}
        matched = [
            e["source"]
            for e in ledger["entries"]
            if any(fnmatch.fnmatchcase(str(Path(e["source"]).relative_to(plan.repo)), p) for p in patterns)
        ]
        _require(bool(matched), "Historical globs select no inventoried artifacts")
        policy["patterns"] = sorted(set(policy["patterns"]) | set(patterns))
        policy["decisions"].append({"patterns": patterns, "reason": reason, "files": len(matched)})
        _save(path, policy)
        return {"classified_files": len(matched), "policy": str(path)}


def _verify_sources(ledger: dict, *, allow_deleted: bool = False) -> None:
    for entry in ledger["entries"]:
        path = Path(entry["source"])
        if allow_deleted and not path.exists() and not path.is_symlink():
            continue
        _require(file_identity(path) == entry["original"], f"Changed source: {path}")


def _verify_backups(state: Path, ledger: dict) -> None:
    snapshots = _json(state / "SOURCE_SNAPSHOT.json")
    _require(_digest(snapshots) == ledger["source_snapshot_sha256"], "Pinned producer snapshot ledger changed")
    for record in snapshots.values():
        _require(_bound(record, file_identity(Path(record["path"]))), f"Changed source snapshot: {record['path']}")
    for entry in ledger["entries"]:
        if "backup" in entry:
            _require(
                file_identity(Path(entry["backup"])) == entry["original"], f"Changed original backup: {entry['backup']}"
            )


def verify_copies(state: Path) -> dict:
    """Verify the caller-supplied copy against every original identity.

    Parameters
    ----------
    state
        Sealed migration state.

    Returns
    -------
    dict
        Number of verified copied entries.
    """
    with _locked(state):
        plan, ledger = _load(state)
        _require(
            not (state / "COMMITTING.json").exists(), "Rebind has started; use finalize to verify relocated identities"
        )
        _verify_sources(ledger)
        _verify_backups(state, ledger)
        copies = {}
        for directory in ledger["directories"]:
            destination = Path(directory["destination"])
            _safe_parent(destination, plan.shared)
            _require(
                destination.is_dir() and not destination.is_symlink(), f"Missing/conflicting directory: {destination}"
            )
        for entry in ledger["entries"]:
            destination = Path(entry["destination"])
            _safe_parent(destination, plan.shared)
            actual = file_identity(destination)
            _require(_same_bytes(actual, entry["original"]), f"Missing/conflicting copy: {destination}")
            copies[entry["source"]] = actual
        result = {"ledger_sha256": _digest(ledger), "copies": copies}
        _save(state / "COPY_VERIFIED.json", result)
        return {"verified_files": len(copies)}


class Rebinding:
    """Construct and stage the operational identity dependency graph."""

    def __init__(self, plan: Plan, ledger: dict, state: Path, copies: dict):
        self.plan, self.ledger, self.state, self.copies = plan, ledger, state, copies
        self.entries = {
            entry["source"]: {**entry, "historical": entry["historical"] or plan.history(Path(entry["source"]))}
            for entry in ledger["entries"]
        }
        self.snapshots = _json(state / "SOURCE_SNAPSHOT.json")
        self.issues: list[dict] = []
        self.documents: set[str] = set()
        self.known_paths = set(self.entries) | {d["source"] for d in ledger["directories"]}
        self.issue_keys: set[tuple] = set()
        self.digests: dict[str, list[tuple[str, str]]] = {}
        self.dependencies: dict[str, set[str]] = {}
        self.results = dict(copies)
        self.rewritten_digests: dict[str, str] = {}
        self.staged: dict[str, str] = {}
        self.sqlite_checks: dict[str, list[dict]] = {}
        self.execution_targets: dict[str, set[str]] = {}
        self.active: set[str] = set()
        self.done: set[str] = set()
        for source, entry in self.entries.items():
            if entry["original"]["kind"] != "file" or entry["historical"]:
                continue
            path = Path(source)
            if path.suffix.lower() == ".json":
                try:
                    document = _json(Path(entry["backup"]))
                except (ValueError, KeyError) as error:
                    self.issue(source, "unreadable-json", str(error))
                    continue
                self.documents.add(source)
                self.digests.setdefault(_digest(document), []).append((source, "canonical"))
                self.digests.setdefault(entry["original"]["sha256"], []).append((source, "file"))
        for source in self.documents:
            document = _json(Path(self.entries[source]["backup"]))
            self.execution_targets[source] = self._execution_paths(document)
            if "storage_relocation" in document:
                self.issue(
                    source, "reserved-storage-relocation", "Operational input already contains storage_relocation"
                )
        # Only retain digest/dependency indexes, not 137k parsed JSON trees.
        for source in self.documents:
            self.dependencies[source] = set(self.execution_targets[source])
            self.transform(_json(Path(self.entries[source]["backup"])), source, collect=True)

    def issue(self, source: str, code: str, detail: str, *, blocking: bool = True) -> None:
        record = {"source": source, "code": code, "detail": detail, "blocking": blocking}
        identity = (source, code, detail, blocking)
        if identity not in self.issue_keys:
            self.issue_keys.add(identity)
            self.issues.append(record)

    def _execution_paths(self, value: Any, key: str = "") -> set[str]:  # noqa: C901, PLR0912
        """Return inventoried regular files named by preserved execution fields."""
        if key in HISTORY_KEYS:
            raw = []
            pending = [value]
            while pending:
                item = pending.pop()
                if isinstance(item, str):
                    raw.append(item)
                elif isinstance(item, (list, tuple)):
                    pending.extend(item)
            targets = set()
            for text in raw:
                try:
                    tokens = [text, *shlex.split(text)]
                except ValueError:
                    tokens = [text, *text.split()]
                for token in tokens:
                    for candidate in (token, token.split("=", 1)[-1]):
                        old = self.plan.old_path(candidate)
                        entry = self.entries.get(str(old))
                        if entry and entry["original"]["kind"] == "file":
                            targets.add(str(old))
            return targets
        if isinstance(value, dict):
            result = set()
            for child_key, child in value.items():
                result.update(self._execution_paths(child, child_key))
            return result
        if isinstance(value, list):
            result = set()
            for child in value:
                result.update(self._execution_paths(child, key))
            return result
        return set()

    def relocation_record(self, source: str) -> dict | None:
        """Build explicit live locators while retaining original execution text."""
        targets = self.execution_targets[source]
        if not targets:
            return None
        backup = Path(self.entries[source]["backup"])
        original = file_identity(backup)
        return {
            "schema": "artifact_storage_relocation/v1",
            "original_manifest": {"path": str(backup), **{key: original[key] for key in IDENTITY_KEYS}},
            "execution_paths": {
                target: {
                    "path": self.entries[target]["destination"],
                    **{key: self.results[target][key] for key in IDENTITY_KEYS},
                }
                for target in sorted(targets)
            },
        }

    def target(self, text: str) -> tuple[str, dict] | None:
        old = self.plan.old_path(text)
        if old is None:
            return None
        key = str(old)
        if key in self.snapshots:
            return key, self.snapshots[key]
        entry = self.entries.get(key)
        if entry and entry["original"]["kind"] == "symlink":
            # A JSON identity describes a symlink's referent, not its link bytes.
            target = _absolute(entry["original"]["target"], old.parent)
            key = str(target)
            entry = self.entries.get(key)
        return (key, entry["original"]) if entry and entry["original"]["kind"] == "file" else None

    def transform(  # noqa: C901, PLR0911, PLR0912, PLR0915
        self, value: Any, source: str, *, collect: bool = False, key: str = ""
    ) -> Any:
        if key in HISTORY_KEYS:
            text = json.dumps(value)
            if any(str(alias / root) in text for alias in self.plan.aliases for root in ("outputs", "logs")):
                self.issue(
                    source,
                    "preserved-execution-contract",
                    f"{key}: original execution text retained; live validators must use relocation lineage, not execute/reinterpret this history",
                    blocking=False,
                )
            return value
        if isinstance(value, dict):
            if isinstance(value.get("path"), str) and any(k in value for k in IDENTITY_KEYS):
                target = self.target(value["path"])
                if target:
                    target_key, old = target
                    snapshot = target_key in self.snapshots
                    matched = (
                        value.get("sha256") == old.get("sha256") and value.get("size", old["size"]) == old["size"]
                        if snapshot
                        else _bound(value, old)
                    )
                    if not matched:
                        self.issue(source, "stale-identity", value["path"], blocking=False)
                        # Preserve every assertion, changing only its location.
                        result = dict(value)
                        if target_key in self.snapshots:
                            return result
                        result["path"] = self.plan.translate(value["path"])
                        return result
                    if snapshot:
                        result = dict(value)
                        if value.get("mtime_ns", old["mtime_ns"]) != old["mtime_ns"]:
                            self.issue(
                                source,
                                "producer-metadata-drift",
                                f"{value['path']}: recorded mtime_ns={value.get('mtime_ns')}, preserved snapshot mtime_ns={old['mtime_ns']}; sha256 and size match",
                                blocking=False,
                            )
                        result["path"] = old["path"]
                        result.update({k: old[k] for k in IDENTITY_KEYS if k in value})
                        return result
                    if self.entries[target_key]["historical"] and Path(target_key).suffix.lower() in {
                        ".json",
                        ".sqlite",
                        ".sqlite3",
                        ".db",
                        ".duckdb",
                    }:
                        if key in {"baseline_layout", "source_layout", "historical_manifest", "original_manifest"}:
                            self.issue(source, "historical-manifest-assertion", f"{key}: {target_key}", blocking=False)
                        else:
                            self.issue(source, "archived-operational-dependency", target_key)
                    if collect:
                        self.dependencies[source].add(target_key)
                        return value
                    result = {
                        k: self.transform(v, source, key=k)
                        for k, v in value.items()
                        if k not in IDENTITY_KEYS and k != "path"
                    }
                    result["path"] = self.entries[target_key]["destination"]
                    result.update({k: self.results[target_key][k] for k in IDENTITY_KEYS if k in value})
                    return result
                if self.plan.translate(value["path"]) != value["path"]:
                    link = self.entries.get(str(self.plan.old_path(value["path"])))
                    if (
                        link
                        and link["original"]["kind"] == "symlink"
                        and not _inside(
                            _absolute(link["original"]["target"], Path(link["source"]).parent), self.plan.repo
                        )
                    ):
                        self.issue(source, "external-link-identity-preserved", value["path"], blocking=False)
                        return {**value, "path": self.plan.translate(value["path"])}
                    self.issue(source, "unbound-local-identity", value["path"])
            return {k: self.transform(v, source, collect=collect, key=k) for k, v in value.items()}
        if isinstance(value, list):
            return [self.transform(v, source, collect=collect, key=key) for v in value]
        if not isinstance(value, str):
            return value
        if key.endswith("sha256") and value in self.digests:
            candidates = self.digests[value]
            if collect:
                self.dependencies[source].update(target for target, _ in candidates)
                return value
            updated = {
                self.rewritten_digests[target] if style == "canonical" else self.results[target]["sha256"]
                for target, style in candidates
            }
            if len(updated) != 1:
                self.issue(
                    source, "ambiguous-digest", f"{key}={value}: identical original documents now have distinct digests"
                )
                return value
            return updated.pop()
        if key in {"work_sha256", "binding_sha256", "configuration_sha256"} and value not in self.digests:
            self.issue(
                source,
                "unresolved-digest-contract",
                f"{key}={value}; no matching original canonical JSON or file digest",
            )
        mapped = self.plan.translate(value)
        if mapped != value:
            old = self.plan.old_path(value)
            known = str(old) in self.known_paths
            if not known:
                self.issue(source, "missing-path", value)
            return mapped
        if any(str(alias / "outputs") in value or str(alias / "logs") in value for alias in self.plan.aliases):
            self.issue(source, "embedded-path-contract", f"{key}: {value[:240]}")
        return value

    def stage_path(self, source: str) -> Path:
        return self.state / "staged" / str(Path(source).relative_to(self.plan.repo))

    def process(self, source: str) -> None:  # noqa: C901, PLR0912
        if source in self.done:
            return
        if source in self.active:
            raise RelocationError(f"Identity/digest cycle: {source}")
        self.active.add(source)
        entry = self.entries[source]
        original = entry["original"]
        path = Path(source)
        destination = Path(entry["destination"])
        staged = self.stage_path(source)
        if original["kind"] == "symlink":
            target = _absolute(original["target"], path.parent)
            relocated = self.plan.translate(str(target))
            new_target = relocated if relocated != str(target) else str(target)
            # Absolute external links can remain byte-identical; relative ones
            # must retain their original referent after the containing move.
            current_target = _absolute(original["target"], destination.parent)
            if current_target != Path(new_target):
                staged.parent.mkdir(parents=True, exist_ok=True)
                if staged.is_symlink():
                    staged.unlink()
                os.symlink(new_target, staged)
                os.utime(staged, ns=(original["mtime_ns"], original["mtime_ns"]), follow_symlinks=False)
                self.staged[source] = str(staged)
                self.results[source] = file_identity(staged)
        elif not entry["historical"]:
            if source in self.documents:
                for dependency in sorted(self.dependencies[source]):
                    self.process(dependency)
                original_document = _json(Path(entry["backup"]))
                rewritten = self.transform(original_document, source)
                relocation = self.relocation_record(source)
                if relocation is not None:
                    rewritten["storage_relocation"] = relocation
                self.rewritten_digests[source] = _digest(rewritten)
                if rewritten != original_document:
                    _save(staged, rewritten)
                    self.staged[source] = str(staged)
                    self.results[source] = file_identity(staged)
            elif path.suffix.lower() in {".sqlite", ".sqlite3", ".db"}:
                self.sqlite(source, staged)
            elif path.suffix.lower() in {".duckdb", ".wal"}:
                self.issue(
                    source,
                    "opaque-checkpoint",
                    "Classify this checkpoint explicitly as historical; relocation does not promise resumability",
                )
            elif path.suffix.lower() in {".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf"}:
                self.issue(
                    source,
                    "unsupported-operational-config",
                    "Classify as historical or supply a reviewed format-specific relocation before inventory",
                )
        self.active.remove(source)
        self.done.add(source)

    def sqlite(self, source: str, staged: Path) -> None:  # noqa: C901, PLR0912, PLR0915
        entry = self.entries[source]
        path = Path(entry["destination"])
        with path.open("rb") as stream:
            if stream.read(16) != b"SQLite format 3\x00":
                self.issue(source, "unknown-database", "Not SQLite; classify explicitly as historical")
                return
        for suffix in ("-wal", "-journal", "-shm"):
            companion = self.entries.get(source + suffix)
            if companion and companion["original"]["size"]:
                self.issue(
                    source,
                    "sqlite-journal",
                    f"Nonempty {suffix}; preserve database and journal as historical, never checkpoint originals",
                )
                return
        # immutable=1 prevents accidental recovery/checkpointing of copied files.
        connection = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        updates = []
        try:
            tables = [r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            for table in tables:
                quoted = '"' + table.replace('"', '""') + '"'
                columns = [r[1] for r in connection.execute(f"PRAGMA table_info({quoted})")]
                paths = [name for name in columns if name.lower() in PATH_COLUMNS or name.lower().endswith("_path")]
                if not paths:
                    if table.lower() in SQL_METADATA_TABLES and {"key", "value"} <= set(columns):
                        # Table is selected from sqlite_master and safely double-quoted above.
                        for metadata_key, metadata_value in connection.execute(
                            f"SELECT key,value FROM {quoted}"  # noqa: S608
                        ):
                            if (
                                isinstance(metadata_value, str)
                                and self.plan.translate(metadata_value) != metadata_value
                            ):
                                self.issue(
                                    source,
                                    "sqlite-key-value-contract",
                                    f"{table}.{metadata_key}; no unreviewed metadata rewrite",
                                )
                    continue
                if table.lower() not in SQL_METADATA_TABLES:
                    self.issue(source, "sqlite-unknown-path-table", f"{table}: {paths}; scientific rows not inspected")
                    continue
                _require("rowid" not in columns, f"Unsupported explicit rowid column: {source}:{table}")
                try:
                    # Table is selected from sqlite_master and safely double-quoted above.
                    rows = connection.execute(f"SELECT rowid,* FROM {quoted}")  # noqa: S608
                    for row in rows:
                        record = dict(zip(columns, row[1:], strict=True))
                        changes = {}
                        for column in paths:
                            value = record[column]
                            if not isinstance(value, str):
                                continue
                            mapped = self.plan.translate(value)
                            if mapped == value:
                                continue
                            if column == "path" and "sha256" in record:
                                target = self.target(value)
                                if target and _bound(record, target[1]):
                                    if target[0] in self.snapshots:
                                        mapped = self.snapshots[target[0]]["path"]
                                    else:
                                        self.process(target[0])
                                        mapped = self.entries[target[0]]["destination"]
                                        changes.update(
                                            {k: self.results[target[0]][k] for k in IDENTITY_KEYS if k in record}
                                        )
                                elif target:
                                    self.issue(
                                        source, "stale-sqlite-identity", f"{table}:{row[0]}:{value}", blocking=False
                                    )
                                else:
                                    self.issue(source, "unbound-sqlite-identity", value)
                            elif str(self.plan.old_path(value)) not in self.known_paths:
                                self.issue(source, "sqlite-missing-path", value)
                            changes[column] = mapped
                        if changes:
                            triggers = connection.execute(
                                "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name=?", (table,)
                            ).fetchall()
                            if triggers:
                                self.issue(
                                    source,
                                    "sqlite-metadata-trigger",
                                    f"{table}: {triggers}; cannot guarantee scientific rows stay unchanged",
                                )
                            updates.append((quoted, row[0], changes))
                            self.sqlite_checks.setdefault(source, []).append(
                                {"table": quoted, "rowid": row[0], "changes": changes}
                            )
                except sqlite3.OperationalError as error:
                    self.issue(source, "sqlite-unsupported-table", f"{table}: {error}")
        finally:
            connection.close()
        if not updates:
            return
        # Keep the complete original database before any SQL mutation, including
        # historical page contents. Existing journal/WAL companions stay untouched.
        backup = self.state / "originals" / Path(source).relative_to(self.plan.repo)
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.copy2(path, backup)
        _require(_same_bytes(file_identity(backup), entry["original"]), f"Changed database backup: {backup}")
        staged.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, staged)
        db = sqlite3.connect(staged)
        try:
            db.execute("PRAGMA journal_mode=DELETE")
            with db:
                for table, rowid, changes in updates:
                    assignments = ",".join('"' + k.replace('"', '""') + '"=?' for k in changes)
                    # Identifiers originate from PRAGMA table_info and are safely double-quoted.
                    cursor = db.execute(
                        f"UPDATE {table} SET {assignments} WHERE rowid=?",  # noqa: S608 -- fixed SQL identifiers or escaped file paths; query values are bound
                        (*changes.values(), rowid),
                    )
                    _require(cursor.rowcount == 1, f"SQLite update did not affect exactly one metadata row: {source}")
        finally:
            db.close()
        self.staged[source] = str(staged)
        self.results[source] = file_identity(staged)

    def build(self) -> dict:
        for source in self.entries:
            try:
                self.process(source)
            except (RelocationError, sqlite3.DatabaseError) as error:
                self.issue(source, "graph-contract", str(error))
                self.active.clear()
        return {
            "issues": self.issues,
            "blocking": sum(issue["blocking"] for issue in self.issues),
            "changed_files": len(self.staged),
            "historical_files": sum(e["historical"] for e in self.entries.values()),
        }


def _validate_graph(  # noqa: PLR0913
    state: Path, plan: Plan, ledger: dict, relocated: dict, sqlite_checks: dict, staged: dict | None = None
) -> None:
    """Validate operational JSON bindings and only the edited SQLite metadata rows."""
    staged = staged or {}
    graph = Rebinding(plan, ledger, state, relocated)
    for source in graph.documents:
        path = Path(staged.get(source, graph.entries[source]["destination"]))
        graph.rewritten_digests[source] = _digest(_json(path))
    for source in graph.documents:
        entry = graph.entries[source]
        actual = _json(Path(staged.get(source, entry["destination"])))
        expected = graph.transform(_json(Path(entry["backup"])), source)
        relocation = graph.relocation_record(source)
        if relocation is not None:
            expected["storage_relocation"] = relocation
        _require(actual == expected, f"Post-rebind JSON contract failed: {entry['destination']}")
    _require(
        not any(issue["blocking"] for issue in graph.issues),
        f"Post-rebind graph contains unresolved contracts: {graph.issues[:8]}",
    )
    for source, checks in sqlite_checks.items():
        path = Path(staged.get(source, graph.entries[source]["destination"]))
        connection = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            for check in checks:
                columns = ",".join('"' + key.replace('"', '""') + '"' for key in check["changes"])
                # Columns and table are previously validated, safely quoted identifiers.
                actual = connection.execute(
                    f"SELECT {columns} FROM {check['table']} WHERE rowid=?",  # noqa: S608 -- fixed SQL identifiers or escaped file paths; query values are bound
                    (check["rowid"],),
                ).fetchone()
                _require(
                    actual == tuple(check["changes"].values()),
                    f"Post-rebind SQLite metadata contract failed: {path}:{check['table']}:{check['rowid']}",
                )
        finally:
            connection.close()


def _commit(state: Path, plan: Plan, ledger: dict, transaction: dict) -> dict:
    _require(transaction["ledger_sha256"] == _digest(ledger), "Commit ledger changed")
    _require(transaction["historical"] == plan.historical, "Historical policy changed after staging")
    _verify_sources(ledger)
    _verify_backups(state, ledger)
    entries = {entry["source"]: entry for entry in ledger["entries"]}
    # Verify the entire destination set before the first mutation.
    for source, entry in entries.items():
        destination = Path(entry["destination"])
        _safe_parent(destination, plan.shared)
        actual = file_identity(destination)
        expected = transaction["relocated"][source]
        if actual != expected:
            _require(actual == transaction["copied"][source], f"Destination changed during commit: {destination}")
            _require(source in transaction["staged"], f"Unstaged change: {source}")
            _require(
                file_identity(Path(transaction["staged"][source])) == expected, f"Changed staged artifact: {source}"
            )
    # Staging insertion order is dependency order: children are committed before
    # manifests that bind their relocated identity.
    for source, staged_text in transaction["staged"].items():
        destination = Path(entries[source]["destination"])
        expected = transaction["relocated"][source]
        if file_identity(destination) != expected:
            os.replace(Path(staged_text), destination)
        _require(file_identity(destination) == expected, f"Commit verification failed: {destination}")
    _validate_graph(state, plan, ledger, transaction["relocated"], transaction["sqlite_checks"])
    result = {
        "ledger_sha256": _digest(ledger),
        "relocated": transaction["relocated"],
        "issues": transaction["issues"],
        "database_backups": transaction["database_backups"],
        "historical": plan.historical,
        "sqlite_checks": transaction["sqlite_checks"],
    }
    _save(state / "REBOUND.json", result, exclusive=True)
    return {"rebound_files": len(transaction["staged"]), "stale_assertions": len(transaction["issues"])}


def rebind_artifacts(state: Path, *, apply: bool = False) -> dict:
    """Preview or atomically apply operational provenance rebinding.

    Parameters
    ----------
    state
        Copy-verified migration state.
    apply
        Commit staged files only when no blocking issue remains.

    Returns
    -------
    dict
        Preview issue counts or committed file counts.
    """
    with _locked(state):
        plan, ledger = _load(state)
        _require(not (state / "REBOUND.json").exists(), "Already rebound; use finalize to validate")
        if (state / "COMMITTING.json").exists():
            _require(apply, "Interrupted commit: rerun rebind --apply to resume")
            return _commit(state, plan, ledger, _json(state / "COMMITTING.json"))
        verified = _json(state / "COPY_VERIFIED.json")
        _require(verified["ledger_sha256"] == _digest(ledger), "Inventory changed after copy verification")
        _verify_sources(ledger)
        _verify_backups(state, ledger)
        for entry in ledger["entries"]:
            destination = Path(entry["destination"])
            _safe_parent(destination, plan.shared)
            _require(
                file_identity(destination) == verified["copies"][entry["source"]],
                f"Changed copied destination: {destination}",
            )
        graph = Rebinding(plan, ledger, state, verified["copies"])
        report = graph.build()
        _save(state / "ISSUES.json", report)
        if not apply:
            return report
        _require(not report["blocking"], f"Unresolved operational contracts; see {state / 'ISSUES.json'}")
        _validate_graph(state, plan, ledger, graph.results, graph.sqlite_checks, graph.staged)
        database_backups = {}
        for source in graph.staged:
            if Path(source).suffix.lower() in {".sqlite", ".sqlite3", ".db"}:
                backup = state / "originals" / Path(source).relative_to(plan.repo)
                database_backups[str(backup)] = file_identity(backup)
        transaction = {
            "ledger_sha256": _digest(ledger),
            "copied": verified["copies"],
            "relocated": graph.results,
            "staged": graph.staged,
            "issues": report["issues"],
            "database_backups": database_backups,
            "historical": plan.historical,
            "sqlite_checks": graph.sqlite_checks,
        }
        _save(state / "COMMITTING.json", transaction, exclusive=True)
        return _commit(state, plan, ledger, transaction)


def finalize_artifacts(state: Path, *, delete_originals: bool = False) -> dict:
    """Validate relocated artifacts and optionally unlink unchanged originals.

    Parameters
    ----------
    state
        Successfully rebound migration state.
    delete_originals
        Unlink only sealed, unchanged source entries after validation.

    Returns
    -------
    dict
        Final validation and deletion status.
    """
    with _locked(state):
        plan, ledger = _load(state)
        rebound = _json(state / "REBOUND.json")
        _require(rebound["ledger_sha256"] == _digest(ledger), "Rebound ledger changed")
        _require(rebound["historical"] == plan.historical, "Historical policy changed after commit")
        _require(not any(i["blocking"] for i in rebound["issues"]), "Unresolved operational contracts")
        deleting = (state / "DELETING.json").exists()
        _verify_sources(ledger, allow_deleted=deleting)
        _verify_backups(state, ledger)
        for backup, expected in rebound["database_backups"].items():
            _require(file_identity(Path(backup)) == expected, f"Changed original database backup: {backup}")
        identities = []
        for entry in ledger["entries"]:
            destination = Path(entry["destination"])
            _safe_parent(destination, plan.shared)
            actual = file_identity(destination)
            _require(actual == rebound["relocated"][entry["source"]], f"Changed relocated artifact: {destination}")
            identities.append(
                {
                    "original_path": entry["source"],
                    "original_identity": entry["original"],
                    "relocated_path": str(destination),
                    "relocated_identity": actual,
                    "historical": entry["historical"] or plan.history(Path(entry["source"])),
                }
            )
        _validate_graph(state, plan, ledger, rebound["relocated"], rebound["sqlite_checks"])
        result = {
            "ledger_sha256": _digest(ledger),
            "identities": identities,
            "stale_assertions": rebound["issues"],
            "originals_deleted": False,
        }
        # Publish validated original -> relocated identities before the first unlink.
        _save(state / "VALIDATED.json", result)
        if delete_originals:
            if not deleting:
                _save(state / "DELETING.json", {"ledger_sha256": _digest(ledger)}, exclusive=True)
            else:
                _require(_json(state / "DELETING.json")["ledger_sha256"] == _digest(ledger), "Deletion ledger changed")
            for entry in ledger["entries"]:
                source = Path(entry["source"])
                if not source.exists() and not source.is_symlink():
                    continue
                # Recheck at the deletion boundary, not merely before the bulk pass.
                _require(file_identity(source) == entry["original"], f"Changed source; refusing deletion: {source}")
                source.unlink()
            for directory in sorted(ledger["directories"], key=lambda d: len(Path(d["source"]).parts), reverse=True):
                path = Path(directory["source"])
                if path.exists() and not path.is_symlink():
                    # Newly created/unselected files are never deleted.
                    with contextlib.suppress(OSError):
                        path.rmdir()
            result["originals_deleted"] = True
        _save(state / "FINALIZED.json", result)
        return {
            "validated_files": len(identities),
            "originals_deleted": result["originals_deleted"],
            "ledger": str(state / "FINALIZED.json"),
        }


def _print(result: dict) -> None:
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command("classify-history")
def classify_history_command(
    pattern: list[str] = typer.Option(..., "--pattern"),
    reason: str = typer.Option(...),
    state: Path = typer.Option(DEFAULT_STATE),
) -> None:
    """Archive selected contracts honestly; never mark failed runs resumable."""
    _print(classify_history(state, pattern, reason))


@app.command("make-plan")
def make_plan(output: Path = typer.Option(...), repo: Path = typer.Option(REPO)) -> None:
    """Write a reviewable plan; add explicit historical globs before inventory."""
    _save(output, default_plan(repo), exclusive=True)
    _print({"plan": str(output)})


@app.command("inventory")
def inventory_command(plan: Path = typer.Option(...), state: Path = typer.Option(DEFAULT_STATE)) -> None:
    """Hash originals and preserve configs. Does not copy or delete artifacts."""
    _print(inventory_artifacts(_json(plan), state))


@app.command("verify-copy")
def verify_copy_command(state: Path = typer.Option(DEFAULT_STATE)) -> None:
    """Require original sources and byte-identical copies, including duplicate Fig5."""
    _print(verify_copies(state))


@app.command("rebind")
def rebind_command(
    *,
    state: Path = typer.Option(DEFAULT_STATE),
    apply: bool = typer.Option(default=False),
) -> None:
    """Stage and report the identity graph; --apply commits only with no blockers."""
    _print(rebind_artifacts(state, apply=apply))


@app.command("finalize")
def finalize_command(
    *,
    state: Path = typer.Option(DEFAULT_STATE),
    delete_originals: bool = typer.Option(default=False),
) -> None:
    """Revalidate all bytes; optionally unlink only inventoried unchanged originals."""
    _print(finalize_artifacts(state, delete_originals=delete_originals))


if __name__ == "__main__":
    app()
