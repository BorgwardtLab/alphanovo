import hashlib
import io
import json
import stat
import struct
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.request import Request

import pytest
import torch
from typer.testing import CliRunner

import experiments.benchmark.helixnovo2_audit as audit
import experiments.benchmark.helixnovo2_osv as osv
from experiments.benchmark.helixnovo2_audit import (
    AuditFinding,
    extract_pinned_checkpoint,
    prepare_runtime,
    sanitize_checkpoint,
    scan_tree,
    stage_runtime,
    state_dict_digest,
    validate_archive_members,
    verify_file,
    verify_runtime,
)
from experiments.benchmark.helixnovo2_osv import query_osv_inventory

_SIMILARITY_URL = "https://github.com/bittremieux/GLEAMS/blob/master/gleams/feature/spectrum.py#L154"
_PARSER_URL = (
    "https://github.com/bittremieux/GLEAMS/blob/\n"
    "    8831ad6b7a5fc391f8d3b79dec976b51a2279306/gleams/\n"
    "    ms_io/mzml_io.py#L82-L85"
)


def _zip_info(name: str, mode: int = 0) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name)
    info.create_system = 3
    info.external_attr = mode << 16
    return info


def _write_checkpoint_zip(path: Path, payload: bytes = b"checkpoint") -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr(audit.PINNED_CHECKPOINT_MEMBER, payload)
        archive.writestr(f"{audit.ARCHIVE_PREFIX}README.txt", b"not selected")


def _patch_fixture_archive_constants(monkeypatch: pytest.MonkeyPatch, archive: Path, payload: bytes) -> None:
    monkeypatch.setattr(audit, "PINNED_ARCHIVE_SIZE", archive.stat().st_size)
    monkeypatch.setattr(
        audit,
        "PINNED_ARCHIVE_MD5",
        hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest(),
    )
    monkeypatch.setattr(audit, "PINNED_CHECKPOINT_SIZE", len(payload))


def _runtime_source(root: Path) -> Path:
    source = root / "source"
    (source / "denovo" / "nested").mkdir(parents=True)
    (source / "depthcharge" / "data").mkdir(parents=True)
    (source / "data").mkdir()
    (source / "main.py").write_text("print('model')\n")
    (source / "version.py").write_text("__version__ = '2'\n")
    (source / "__init__.py").write_text("")
    (source / "denovo" / "model.py").write_text("import os\n\ndef cleanup(file):\n    os.remove(file)\n")
    (source / "denovo" / "model_runner.py").write_text(
        "trainer = pl.Trainer(\n"
        '        gpus=config["gpu"],\n'
        '        logger=config["logger"],\n'
        '        max_epochs=config["max_epochs"],\n'
        '        num_sanity_val_steps=config["num_sanity_val_steps"],\n'
        "        strategy=DDPStrategy(find_unused_parameters=False, static_graph=True),\n"
        "    )\n"
    )
    (source / "denovo" / "nested" / "decoder.py").write_text("VALUE = 2\n")
    (source / "depthcharge" / "masses.py").write_text("VALUE = 3\n")
    (source / "depthcharge" / "similarity.py").write_text(f'"""Adapted from {_SIMILARITY_URL}."""\n')
    (source / "depthcharge" / "data" / "parsers.py").write_text(f'"""Adapted from:\n    {_PARSER_URL}\n"""\n')
    (source / "data" / "datasets.py").write_text("VALUE = 4\n")
    (source / "config.yaml").write_text("decoding: greedy\nn_workers: 2\n")
    return source


def _pin_source(source: Path, commit: str | None = None) -> None:
    reference = source / ".git" / "refs" / "heads" / "pinned"
    reference.parent.mkdir(parents=True)
    (source / ".git" / "HEAD").write_text("ref: refs/heads/pinned\n")
    reference.write_text(f"{audit.PINNED_SOURCE_COMMIT if commit is None else commit}\n")


def _prepare_fixture_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, dict[str, object]]:
    source = _runtime_source(tmp_path)
    _pin_source(source)
    checkpoint = io.BytesIO()
    torch.save(
        {
            "epoch": 2,
            "state_dict": {
                "layer.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            },
        },
        checkpoint,
    )
    payload = checkpoint.getvalue()
    archive = tmp_path / "artifact.zip"
    _write_checkpoint_zip(archive, payload)
    _patch_fixture_archive_constants(monkeypatch, archive, payload)
    runtime = tmp_path / "runtime"
    manifest = prepare_runtime(source, archive, runtime)
    return runtime, manifest


def _rewrite_provenance(runtime: Path, manifest: dict[str, object]) -> None:
    (runtime / "provenance.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def test_verify_file_records_size_md5_and_sha256(tmp_path: Path):
    artifact = tmp_path / "artifact.zip"
    artifact.write_bytes(b"trusted fixture")

    result = verify_file(
        artifact,
        artifact.stat().st_size,
        hashlib.md5(artifact.read_bytes(), usedforsecurity=False).hexdigest(),
    )

    assert result == {
        "path": str(artifact),
        "size": artifact.stat().st_size,
        "md5": hashlib.md5(artifact.read_bytes(), usedforsecurity=False).hexdigest(),
        "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    }


@pytest.mark.parametrize(
    ("expected_size", "expected_md5", "message"),
    [
        (1, hashlib.md5(b"trusted fixture", usedforsecurity=False).hexdigest(), "size mismatch"),
        (15, "0" * 32, "MD5 mismatch"),
    ],
)
def test_verify_file_rejects_checksum_mismatches(
    tmp_path: Path,
    expected_size: int,
    expected_md5: str,
    message: str,
):
    artifact = tmp_path / "artifact.zip"
    artifact.write_bytes(b"trusted fixture")

    with pytest.raises(ValueError, match=message):
        verify_file(artifact, expected_size, expected_md5)


@pytest.mark.parametrize(
    "name",
    [
        "/absolute",
        "../escape",
        "root/../../escape",
        "Evaluation_on_MassIVE-KB_dataset/../escape",
        "Evaluation_on_MassIVE-KB_dataset\\escape",
        "wrong-prefix/model.ckpt",
    ],
)
def test_archive_validation_rejects_escaping_or_unexpected_members(name: str):
    with pytest.raises(ValueError, match="unsafe archive member"):
        validate_archive_members([zipfile.ZipInfo(name)])


def test_archive_validation_rejects_duplicate_names():
    name = "Evaluation_on_MassIVE-KB_dataset/config.yaml"
    with pytest.raises(ValueError, match=r"unsafe archive member.*duplicate"):
        validate_archive_members([zipfile.ZipInfo(name), zipfile.ZipInfo(name)])


@pytest.mark.parametrize("file_type", [stat.S_IFLNK, stat.S_IFIFO, stat.S_IFSOCK, stat.S_IFCHR])
def test_archive_validation_rejects_links_and_special_files(file_type: int):
    info = _zip_info(
        "Evaluation_on_MassIVE-KB_dataset/unsafe",
        file_type | 0o644,
    )
    with pytest.raises(ValueError, match="unsafe archive member"):
        validate_archive_members([info])


def test_archive_validation_accepts_regular_files_and_directories():
    validate_archive_members(
        [
            _zip_info("Evaluation_on_MassIVE-KB_dataset/", stat.S_IFDIR | 0o755),
            _zip_info(
                "Evaluation_on_MassIVE-KB_dataset/ModelWeights/model.ckpt",
                stat.S_IFREG | 0o644,
            ),
        ]
    )


def test_pinned_archive_constants_match_publisher_metadata():
    assert audit.PINNED_ARCHIVE_SIZE == 1_558_588_729
    assert audit.PINNED_ARCHIVE_MD5 == "f1c711b0556814c49fc635717147efc3"
    assert audit.PINNED_CHECKPOINT_MEMBER == (
        "Evaluation_on_MassIVE-KB_dataset/ModelWeights/pi-helixnovo2_massivekb.ckpt"
    )
    assert audit.PINNED_CHECKPOINT_SIZE == 493_053_521


def test_extract_pinned_checkpoint_validates_inventory_and_streams_one_member(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    payload = b"checkpoint fixture"
    archive = tmp_path / "artifact.zip"
    _write_checkpoint_zip(archive, payload)
    _patch_fixture_archive_constants(monkeypatch, archive, payload)
    destination = tmp_path / "quarantine" / "published.ckpt"

    manifest = extract_pinned_checkpoint(archive, destination)

    assert destination.read_bytes() == payload
    assert not (destination.parent / "README.txt").exists()
    assert manifest["member"] == audit.PINNED_CHECKPOINT_MEMBER
    assert manifest["member_size"] == len(payload)
    assert manifest["checkpoint_sha256"] == hashlib.sha256(payload).hexdigest()


def test_extract_pinned_checkpoint_rejects_any_unsafe_inventory_member(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    payload = b"checkpoint fixture"
    archive = tmp_path / "artifact.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as handle:
        handle.writestr(audit.PINNED_CHECKPOINT_MEMBER, payload)
        handle.writestr("../escape", b"unsafe")
    _patch_fixture_archive_constants(monkeypatch, archive, payload)

    with pytest.raises(ValueError, match="unsafe archive member"):
        extract_pinned_checkpoint(archive, tmp_path / "out.ckpt")

    assert not (tmp_path / "out.ckpt").exists()


@pytest.mark.parametrize("unsafe", ["encrypted", "compression", "ratio", "total-size"])
def test_archive_validation_rejects_unsafe_encryption_compression_and_bounds(
    unsafe: str,
    monkeypatch: pytest.MonkeyPatch,
):
    info = _zip_info(audit.PINNED_CHECKPOINT_MEMBER, stat.S_IFREG | 0o644)
    info.file_size = 100
    info.compress_size = 100
    if unsafe == "encrypted":
        info.flag_bits |= 0x1
    elif unsafe == "compression":
        info.compress_type = 99
    elif unsafe == "ratio":
        info.compress_size = 1
        monkeypatch.setattr(audit, "MAX_MEMBER_COMPRESSION_RATIO", 10)
    else:
        monkeypatch.setattr(audit, "MAX_TOTAL_UNCOMPRESSED_SIZE", 50)

    with pytest.raises(ValueError, match=r"unsafe archive member|unsafe archive inventory"):
        validate_archive_members([info])


def test_extract_pinned_checkpoint_verifies_crc_before_atomic_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    payload = b"checkpoint fixture"
    archive = tmp_path / "artifact.zip"
    _write_checkpoint_zip(archive, payload)
    with zipfile.ZipFile(archive) as handle:
        info = handle.getinfo(audit.PINNED_CHECKPOINT_MEMBER)
    with archive.open("r+b") as handle:
        handle.seek(info.header_offset)
        header = handle.read(30)
        filename_length, extra_length = struct.unpack("<HH", header[26:30])
        handle.seek(info.header_offset + 30 + filename_length + extra_length)
        first_byte = handle.read(1)
        handle.seek(-1, 1)
        handle.write(bytes([first_byte[0] ^ 0xFF]))
    _patch_fixture_archive_constants(monkeypatch, archive, payload)
    destination = tmp_path / "out.ckpt"
    destination.write_bytes(b"existing")

    with pytest.raises((ValueError, zipfile.BadZipFile), match=r"CRC|checksum"):
        extract_pinned_checkpoint(archive, destination)

    assert destination.read_bytes() == b"existing"


def test_runtime_scan_classifies_exact_risky_patterns(tmp_path: Path):
    (tmp_path / "model.py").write_text(
        "import subprocess\n"
        "endpoint = 'https://invalid.example'\n"
        "password = 'not-a-real-value'\n"
        "path.unlink()\n"
        "note = 'ignore previous instructions'\n"
    )

    findings = scan_tree(tmp_path, runtime=True)

    assert [(finding.category, finding.path.name, finding.line) for finding in findings] == [
        ("process-execution", "model.py", 1),
        ("network-literal", "model.py", 2),
        ("credential-access", "model.py", 3),
        ("destructive-filesystem", "model.py", 4),
        ("prompt-injection", "model.py", 5),
    ]
    assert all(isinstance(finding, AuditFinding) for finding in findings)


def test_scan_tree_does_not_flag_amino_acid_tokens_or_string_replace(tmp_path: Path):
    (tmp_path / "model.py").write_text(
        "token = amino_acids[index]\n"
        "sequence = sequence.replace('I', 'L')\n"
        "api_token = 'credential'\n"
        "os.remove(file)\n"
        "items.remove(value)\n"
        "remove(file)\n"
    )

    findings = scan_tree(tmp_path, runtime=True)

    assert [(finding.category, finding.line) for finding in findings] == [
        ("credential-access", 3),
        ("destructive-filesystem", 4),
        ("destructive-filesystem", 6),
    ]


def test_scan_tree_propagates_scandir_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def denied(path: Path):
        raise PermissionError(f"denied: {path}")

    monkeypatch.setattr(audit.os, "scandir", denied)

    with pytest.raises(PermissionError, match="denied"):
        scan_tree(tmp_path, runtime=True)


def test_stage_runtime_copies_exact_inference_allowlist_and_writes_hashes(tmp_path: Path):
    source = _runtime_source(tmp_path)
    (source / "README.md").write_text("not runtime\n")
    (source / "training.py").write_text("not_selected = True\n")
    (source / "denovo" / "notes.txt").write_text("not runtime\n")
    checkpoint = tmp_path / "safe.ckpt"
    checkpoint.write_bytes(b"fixture")
    runtime = tmp_path / "runtime"

    manifest = stage_runtime(source, checkpoint, runtime)

    assert not (runtime / "source" / "README.md").exists()
    assert not (runtime / "source" / "training.py").exists()
    assert not (runtime / "source" / "denovo" / "notes.txt").exists()
    assert (runtime / "source" / "denovo" / "nested" / "decoder.py").is_file()
    assert (runtime / "source" / "config.yaml").read_text() == "decoding: greedy\nn_workers: 0\n"
    assert (runtime / checkpoint.name).read_bytes() == b"fixture"
    assert manifest["source_commit"] is None
    assert manifest["schema_version"] == 1
    assert [record["path"] for record in manifest["text_replacements"]] == [
        "source/depthcharge/data/parsers.py",
        "source/depthcharge/similarity.py",
        "source/denovo/model_runner.py",
    ]
    assert manifest["allowed_runtime_findings"] == [
        {
            "category": "destructive-filesystem",
            "path": "source/denovo/model.py",
            "line": 4,
            "evidence": "os.remove(file)",
        }
    ]
    assert manifest == json.loads((runtime / "provenance.json").read_text())
    assert set(manifest["files"]) == {
        "safe.ckpt",
        "source/__init__.py",
        "source/config.yaml",
        "source/data/datasets.py",
        "source/denovo/model.py",
        "source/denovo/model_runner.py",
        "source/denovo/nested/decoder.py",
        "source/depthcharge/masses.py",
        "source/depthcharge/similarity.py",
        "source/depthcharge/data/parsers.py",
        "source/main.py",
        "source/version.py",
    }
    for relative_path, digest in manifest["files"].items():
        assert digest == hashlib.sha256((runtime / relative_path).read_bytes()).hexdigest()
    assert "http" not in (runtime / "source" / "depthcharge" / "similarity.py").read_text()
    assert "http" not in (runtime / "source" / "depthcharge" / "data" / "parsers.py").read_text()
    assert "strategy=DDPStrategy" not in (runtime / "source" / "denovo" / "model_runner.py").read_text()


def test_stage_runtime_excludes_hidden_cache_directories(tmp_path: Path):
    source = _runtime_source(tmp_path)
    for relative in (
        "denovo/.hidden/hidden.py",
        "denovo/.ipynb_checkpoints/checkpoint.py",
        "denovo/__pycache__/cached.py",
    ):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("SHOULD_NOT_STAGE = True\n")
    checkpoint = tmp_path / "safe.ckpt"
    checkpoint.write_bytes(b"fixture")

    stage_runtime(source, checkpoint, tmp_path / "runtime")

    assert not (tmp_path / "runtime" / "source" / "denovo" / ".hidden").exists()
    assert not (tmp_path / "runtime" / "source" / "denovo" / ".ipynb_checkpoints").exists()
    assert not (tmp_path / "runtime" / "source" / "denovo" / "__pycache__").exists()


def test_stage_runtime_preserves_required_empty_directories(tmp_path: Path):
    source = _runtime_source(tmp_path)
    (source / "data" / "datasets.py").unlink()
    checkpoint = tmp_path / "safe.ckpt"
    checkpoint.write_bytes(b"fixture")

    stage_runtime(source, checkpoint, tmp_path / "runtime")

    assert (tmp_path / "runtime" / "source" / "data").is_dir()


@pytest.mark.parametrize("relative", ["main.py", "version.py", "denovo", "depthcharge", "data"])
def test_stage_runtime_requires_complete_inference_surface(tmp_path: Path, relative: str):
    source = _runtime_source(tmp_path)
    missing = source / relative
    if missing.is_dir():
        audit.shutil.rmtree(missing)
    else:
        missing.unlink()
    checkpoint = tmp_path / "safe.ckpt"
    checkpoint.write_bytes(b"fixture")

    with pytest.raises(ValueError, match="missing required runtime"):
        stage_runtime(source, checkpoint, tmp_path / "runtime")


def test_stage_runtime_requires_exact_documentation_url_replacements(tmp_path: Path):
    source = _runtime_source(tmp_path)
    (source / "depthcharge" / "similarity.py").write_text('"""No expected reference."""\n')
    checkpoint = tmp_path / "safe.ckpt"
    checkpoint.write_bytes(b"fixture")

    with pytest.raises(ValueError, match="expected runtime text replacement"):
        stage_runtime(source, checkpoint, tmp_path / "runtime")

    assert not (tmp_path / "runtime").exists()


def test_stage_runtime_requires_greedy_decoding(tmp_path: Path):
    source = _runtime_source(tmp_path)
    (source / "config.yaml").write_text("decoding: beam\nn_workers: 2\n")
    checkpoint = tmp_path / "safe.ckpt"
    checkpoint.write_bytes(b"fixture")

    with pytest.raises(ValueError, match="greedy decoding"):
        stage_runtime(source, checkpoint, tmp_path / "runtime")

    assert not (tmp_path / "runtime").exists()


def test_stage_runtime_rejects_cleanup_outside_exact_disposition(tmp_path: Path):
    source = _runtime_source(tmp_path)
    (source / "data" / "datasets.py").write_text("import os\nos.remove(file)\n")
    checkpoint = tmp_path / "safe.ckpt"
    checkpoint.write_bytes(b"fixture")

    with pytest.raises(ValueError, match="runtime audit finding"):
        stage_runtime(source, checkpoint, tmp_path / "runtime")


@pytest.mark.parametrize("config", ["n_workers: 0\n", "n_workers: 2\nn_workers: 2\n"])
def test_stage_runtime_requires_exactly_one_worker_setting(tmp_path: Path, config: str):
    source = _runtime_source(tmp_path)
    (source / "config.yaml").write_text(config)
    checkpoint = tmp_path / "safe.ckpt"
    checkpoint.write_bytes(b"fixture")
    runtime = tmp_path / "runtime"

    with pytest.raises(ValueError, match="exactly one n_workers: 2"):
        stage_runtime(source, checkpoint, runtime)

    assert not runtime.exists()


def test_stage_runtime_rejects_symlinks_in_allowed_directories(tmp_path: Path):
    source = _runtime_source(tmp_path)
    (source / "target.txt").write_text("fixture")
    (source / "denovo" / "linked.txt").symlink_to(source / "target.txt")
    checkpoint = tmp_path / "safe.ckpt"
    checkpoint.write_bytes(b"fixture")

    with pytest.raises(ValueError, match="symlink"):
        stage_runtime(source, checkpoint, tmp_path / "runtime")


def test_stage_runtime_propagates_scandir_errors_without_partial_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = _runtime_source(tmp_path)
    checkpoint = tmp_path / "safe.ckpt"
    checkpoint.write_bytes(b"fixture")
    runtime = tmp_path / "runtime"
    real_scandir = audit.os.scandir

    def denied(path: Path):
        if not isinstance(path, int) and Path(path) == source / "denovo":
            raise PermissionError(f"denied: {path}")
        return real_scandir(path)

    monkeypatch.setattr(audit.os, "scandir", denied)

    with pytest.raises(PermissionError, match="denied"):
        stage_runtime(source, checkpoint, runtime)

    assert not runtime.exists()


def test_stage_runtime_rejects_every_runtime_scan_finding(tmp_path: Path):
    source = _runtime_source(tmp_path)
    (source / "denovo" / "model.py").write_text("endpoint = 'https://invalid.example'\n")
    checkpoint = tmp_path / "safe.ckpt"
    checkpoint.write_bytes(b"fixture")
    runtime = tmp_path / "runtime"

    with pytest.raises(ValueError, match=r"runtime audit finding.*network-literal"):
        stage_runtime(source, checkpoint, runtime)

    assert not runtime.exists()


def test_prepare_runtime_pins_source_extracts_sanitizes_and_verifies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime, manifest = _prepare_fixture_runtime(tmp_path, monkeypatch)

    checkpoint = runtime / audit.PINNED_SANITIZED_CHECKPOINT_NAME
    assert checkpoint.is_file()
    assert set(runtime.iterdir()) == {runtime / "source", checkpoint, runtime / "provenance.json"}
    assert manifest["source_commit"] == audit.PINNED_SOURCE_COMMIT
    assert manifest["archive"]["member"] == audit.PINNED_CHECKPOINT_MEMBER
    assert (
        manifest["checkpoint_sanitization"]["destination_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    )

    verification = verify_runtime(runtime)

    assert verification == {
        "checkpoint_state_dict_sha256": manifest["checkpoint_sanitization"]["state_dict_sha256"],
        "files_verified": len(manifest["files"]),
        "source_commit": audit.PINNED_SOURCE_COMMIT,
    }


def test_prepare_runtime_rejects_unpinned_source_without_partial_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = _runtime_source(tmp_path)
    _pin_source(source, "0" * 40)
    payload = b"not reached"
    archive = tmp_path / "artifact.zip"
    _write_checkpoint_zip(archive, payload)
    _patch_fixture_archive_constants(monkeypatch, archive, payload)
    runtime = tmp_path / "runtime"

    with pytest.raises(ValueError, match="pinned source commit"):
        prepare_runtime(source, archive, runtime)

    assert not runtime.exists()


def test_prepare_runtime_sanitization_rejection_leaves_no_partial_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = _runtime_source(tmp_path)
    _pin_source(source)
    checkpoint = io.BytesIO()
    torch.save(
        {
            "state_dict": {"weight": torch.tensor([1])},
            "unsafe": Path("not-allowed"),
        },
        checkpoint,
    )
    payload = checkpoint.getvalue()
    archive = tmp_path / "artifact.zip"
    _write_checkpoint_zip(archive, payload)
    _patch_fixture_archive_constants(monkeypatch, archive, payload)
    runtime = tmp_path / "runtime"

    with pytest.raises(ValueError, match="unsafe checkpoint globals"):
        prepare_runtime(source, archive, runtime)

    assert not runtime.exists()


def test_prepare_runtime_verification_rejection_leaves_no_partial_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = _runtime_source(tmp_path)
    _pin_source(source)
    checkpoint = io.BytesIO()
    torch.save({"state_dict": {"weight": torch.tensor([1])}}, checkpoint)
    payload = checkpoint.getvalue()
    archive = tmp_path / "artifact.zip"
    _write_checkpoint_zip(archive, payload)
    _patch_fixture_archive_constants(monkeypatch, archive, payload)
    runtime = tmp_path / "runtime"

    def reject_runtime(_runtime: Path) -> dict[str, object]:
        raise ValueError("post-stage verification failed")

    monkeypatch.setattr(audit, "verify_runtime", reject_runtime)

    with pytest.raises(ValueError, match="post-stage verification failed"):
        prepare_runtime(source, archive, runtime)

    assert not runtime.exists()


def test_verify_runtime_rejects_unmanifested_extra_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime, _ = _prepare_fixture_runtime(tmp_path, monkeypatch)
    extra = runtime / "source" / "denovo" / "extra.py"
    extra.write_text("VALUE = 1\n")

    with pytest.raises(ValueError, match=r"unexpected runtime file|runtime file inventory"):
        verify_runtime(runtime)


def test_verify_runtime_rejects_hash_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime, _ = _prepare_fixture_runtime(tmp_path, monkeypatch)
    (runtime / "source" / "main.py").write_text("print('tampered')\n")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_runtime(runtime)


def test_verify_runtime_rejects_semantically_modified_config_with_matching_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime, manifest = _prepare_fixture_runtime(tmp_path, monkeypatch)
    config = runtime / "source" / "config.yaml"
    config.write_text("decoding: beam\nn_workers: 0\n")
    manifest["files"]["source/config.yaml"] = hashlib.sha256(config.read_bytes()).hexdigest()
    _rewrite_provenance(runtime, manifest)

    with pytest.raises(ValueError, match="greedy decoding"):
        verify_runtime(runtime)


def test_verify_runtime_rejects_manifest_source_commit_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime, manifest = _prepare_fixture_runtime(tmp_path, monkeypatch)
    manifest["source_commit"] = "0" * 40
    _rewrite_provenance(runtime, manifest)

    with pytest.raises(ValueError, match="pinned source commit"):
        verify_runtime(runtime)


def test_verify_runtime_rejects_boolean_schema_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime, manifest = _prepare_fixture_runtime(tmp_path, monkeypatch)
    manifest["schema_version"] = True
    _rewrite_provenance(runtime, manifest)

    with pytest.raises(ValueError, match="schema_version"):
        verify_runtime(runtime)


def test_verify_runtime_rejects_symlinked_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime, _ = _prepare_fixture_runtime(tmp_path, monkeypatch)
    main = runtime / "source" / "main.py"
    target = tmp_path / "outside.py"
    target.write_text(main.read_text())
    main.unlink()
    main.symlink_to(target)

    with pytest.raises(ValueError, match="symlink"):
        verify_runtime(runtime)


def test_verify_runtime_rejects_invalid_checkpoint_with_matching_file_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime, manifest = _prepare_fixture_runtime(tmp_path, monkeypatch)
    checkpoint = runtime / audit.PINNED_SANITIZED_CHECKPOINT_NAME
    torch.save({"state_dict": {}}, checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    manifest["files"][audit.PINNED_SANITIZED_CHECKPOINT_NAME] = digest
    manifest["checkpoint_sanitization"]["destination_sha256"] = digest
    _rewrite_provenance(runtime, manifest)

    with pytest.raises(ValueError, match="non-empty state_dict"):
        verify_runtime(runtime)


def test_audit_typer_app_exposes_prepare_scan_and_verify_commands():
    command_names = {command.name for command in audit.app.registered_commands}

    assert command_names == {"prepare", "scan-source", "verify-runtime"}


class _FakeResponse(io.BytesIO):
    status = 200


def test_query_osv_inventory_transmits_only_normalized_package_coordinates(tmp_path: Path):
    inventory = [
        {
            "name": "My_Package.Name",
            "version": "1.2.3",
            "license": "private metadata",
            "license_expression": None,
        },
        {"name": "Torch", "version": "2.10.0+cu128", "license": "BSD"},
    ]
    inventory_path = tmp_path / "inventory.json"
    inventory_path.write_text(json.dumps(inventory))
    response = {"results": [{}, {"vulns": [{"id": "OSV-1"}]}]}
    requests: list[tuple[Request, float]] = []

    def opener(request: Request, *, timeout: float):
        requests.append((request, timeout))
        return _FakeResponse(json.dumps(response).encode())

    output_path = tmp_path / "audit" / "osv.json"
    record = query_osv_inventory(inventory_path, output_path, opener=opener)

    assert len(requests) == 1
    request, timeout = requests[0]
    assert request.full_url == "https://api.osv.dev/v1/querybatch"
    assert request.get_method() == "POST"
    assert timeout > 0
    assert json.loads(request.data) == {
        "queries": [
            {
                "package": {"ecosystem": "PyPI", "name": "my-package-name"},
                "version": "1.2.3",
            },
            {
                "package": {"ecosystem": "PyPI", "name": "torch"},
                "version": "2.10.0+cu128",
            },
        ]
    }
    assert b"private metadata" not in request.data
    assert record == {
        "inventory": inventory,
        "query": json.loads(request.data),
        "response": response,
    }
    assert json.loads(output_path.read_text()) == record


@pytest.mark.parametrize("version", ["", "*", "latest", ">=1.2", "1.2,!=1.3", "1.2 1.3"])
def test_query_osv_inventory_rejects_unpinned_or_unparsable_versions(tmp_path: Path, version: str):
    inventory_path = tmp_path / "inventory.json"
    inventory_path.write_text(json.dumps([{"name": "package", "version": version}]))

    def opener(request: Request, *, timeout: float):
        pytest.fail(f"network opener called for invalid inventory: {request=} {timeout=}")

    with pytest.raises(ValueError, match="version"):
        query_osv_inventory(inventory_path, tmp_path / "out.json", opener=opener)


def test_query_osv_inventory_rejects_malformed_response_without_replacing_output(tmp_path: Path):
    inventory_path = tmp_path / "inventory.json"
    inventory_path.write_text(json.dumps([{"name": "package", "version": "1.2.3"}]))
    output_path = tmp_path / "out.json"
    output_path.write_text("existing")

    def opener(request: Request, *, timeout: float):
        return _FakeResponse(b'{"results": []}')

    with pytest.raises(ValueError, match="OSV response"):
        query_osv_inventory(inventory_path, output_path, opener=opener)

    assert output_path.read_text() == "existing"


def test_osv_module_import_does_not_import_torch():
    command = "import sys; import experiments.benchmark.helixnovo2_osv; print('torch' in sys.modules)"

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", command],
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == "False"


def test_osv_typer_cli_dispatches_query_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    inventory = tmp_path / "inventory.json"
    output = tmp_path / "out.json"
    calls: list[tuple[Path, Path]] = []

    def fake_query(inventory_path: Path, output_path: Path) -> dict[str, object]:
        calls.append((inventory_path, output_path))
        return {"response": {"results": []}}

    monkeypatch.setattr(osv, "query_osv_inventory", fake_query)

    result = CliRunner().invoke(osv.app, ["query-osv", str(inventory), str(output)])

    assert result.exit_code == 0
    assert calls == [(inventory, output)]
    assert json.loads(result.stdout) == {"response": {"results": []}}


def test_state_dict_digest_is_order_and_layout_independent():
    noncontiguous = torch.arange(12, dtype=torch.float32).reshape(3, 4).T
    first = {"z.weight": noncontiguous, "a.bias": torch.tensor([1, 2], dtype=torch.int64)}
    second = {"a.bias": first["a.bias"].clone(), "z.weight": noncontiguous.contiguous()}

    assert state_dict_digest(first) == state_dict_digest(second)


def test_state_dict_digest_hashes_logical_complex_values():
    conjugated = torch.tensor([1 + 2j, 3 + 4j]).conj()

    assert state_dict_digest({"weight": conjugated}) == state_dict_digest({"weight": conjugated.resolve_conj()})


def test_sanitize_checkpoint_roundtrips_only_primitive_metadata_and_tensors(tmp_path: Path):
    source = tmp_path / "source.ckpt"
    payload = {
        "epoch": 2,
        "global_step": 9,
        "pytorch-lightning_version": "1.9.3",
        "loops": {"fit": {"count": 1, "flags": [True, None]}},
        "state_dict": {
            "layer.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "layer.bias": torch.tensor([1, 2], dtype=torch.int64),
        },
    }
    torch.save(payload, source)

    destination = tmp_path / "sanitized.ckpt"
    manifest = sanitize_checkpoint(source, destination)
    observed = torch.load(destination, map_location="cpu", weights_only=True)

    assert manifest["state_dict_sha256"] == state_dict_digest(observed["state_dict"])
    assert manifest["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert manifest["destination_sha256"] == hashlib.sha256(destination.read_bytes()).hexdigest()
    assert observed.keys() == payload.keys()
    assert observed["loops"] == payload["loops"]
    for key, tensor in payload["state_dict"].items():
        assert torch.equal(observed["state_dict"][key], tensor)
    assert torch.serialization.get_unsafe_globals_in_checkpoint(destination) == []


def test_sanitize_checkpoint_roundtrips_scalar_multibyte_buffer(tmp_path: Path):
    source = tmp_path / "source.ckpt"
    scalar = torch.tensor(7, dtype=torch.int64)
    torch.save({"state_dict": {"step": scalar}}, source)

    destination = tmp_path / "sanitized.ckpt"
    manifest = sanitize_checkpoint(source, destination)
    observed = torch.load(destination, map_location="cpu", weights_only=True)

    assert observed["state_dict"]["step"].shape == torch.Size([])
    assert torch.equal(observed["state_dict"]["step"], scalar)
    assert manifest["state_dict_sha256"] == state_dict_digest(observed["state_dict"])


def test_sanitize_checkpoint_rejects_unsafe_globals_before_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "unsafe.ckpt"
    torch.save(
        {
            "state_dict": {"weight": torch.tensor([1])},
            "callback": Path("unexpected"),
        },
        source,
    )
    load_called = False

    def unexpected_load(*args, **kwargs):
        nonlocal load_called
        load_called = True
        pytest.fail(f"unsafe checkpoint was loaded: {args=} {kwargs=}")

    monkeypatch.setattr(torch, "load", unexpected_load)

    with pytest.raises(ValueError, match="unsafe checkpoint globals"):
        sanitize_checkpoint(source, tmp_path / "out.ckpt")

    assert not load_called


@pytest.mark.parametrize(
    ("state_dict", "message"),
    [
        ({}, "non-empty"),
        ({1: torch.tensor([1])}, "string-keyed"),
        ({"weight": [1, 2]}, "tensors only"),
    ],
)
def test_sanitize_checkpoint_rejects_invalid_state_dict(
    tmp_path: Path,
    state_dict: dict[object, object],
    message: str,
):
    source = tmp_path / "invalid.ckpt"
    torch.save({"state_dict": state_dict}, source)
    destination = tmp_path / "out.ckpt"

    with pytest.raises(ValueError, match=message):
        sanitize_checkpoint(source, destination)

    assert not destination.exists()


def test_sanitize_checkpoint_preserves_existing_destination_on_rejection(tmp_path: Path):
    source = tmp_path / "invalid.ckpt"
    torch.save({"state_dict": {}}, source)
    destination = tmp_path / "out.ckpt"
    destination.write_bytes(b"existing")

    with pytest.raises(ValueError, match="non-empty"):
        sanitize_checkpoint(source, destination)

    assert destination.read_bytes() == b"existing"
