import hashlib
import json
import zlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from experiments.benchmark import pihelixnovo_checkpoint
from experiments.benchmark.helixnovo2_audit import state_dict_digest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_prepare_checkpoint_verifies_sanitizes_and_attests(monkeypatch, tmp_path: Path):
    checkpoint = tmp_path / "published.ckpt"
    state_dict = {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    torch.save({"state_dict": state_dict, "epoch": 7}, checkpoint)
    payload = checkpoint.read_bytes()

    archive = tmp_path / "published.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr(pihelixnovo_checkpoint.CHECKPOINT_MEMBER, payload)

    monkeypatch.setattr(pihelixnovo_checkpoint, "ARCHIVE_SIZE", archive.stat().st_size)
    monkeypatch.setattr(pihelixnovo_checkpoint, "ARCHIVE_SHA256", _sha256(archive))
    monkeypatch.setattr(pihelixnovo_checkpoint, "CHECKPOINT_SIZE", len(payload))
    monkeypatch.setattr(pihelixnovo_checkpoint, "CHECKPOINT_CRC32", f"{zlib.crc32(payload):08x}")
    monkeypatch.setattr(pihelixnovo_checkpoint, "CHECKPOINT_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(pihelixnovo_checkpoint, "STATE_DICT_SHA256", state_dict_digest(state_dict))

    destination = tmp_path / "sanitized.ckpt"
    provenance = tmp_path / "provenance.json"
    result = pihelixnovo_checkpoint.prepare_checkpoint(archive, destination, provenance)

    assert destination.is_file()
    assert result == json.loads(provenance.read_text())
    assert result["sanitization"]["source_sha256"] == hashlib.sha256(payload).hexdigest()
    assert result["sanitization"]["state_dict_sha256"] == state_dict_digest(state_dict)
    loaded = torch.load(destination, map_location="cpu", weights_only=True)
    assert loaded["epoch"] == 7
    assert torch.equal(loaded["state_dict"]["weight"], state_dict["weight"])
