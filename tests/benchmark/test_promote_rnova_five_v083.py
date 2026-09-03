import hashlib
import json
from pathlib import Path

import pytest

from experiments.benchmark import promote_rnova_five_v083 as promotion


def _write_mgf(path: Path, rows: int) -> None:
    spectra = [f"BEGIN IONS\nTITLE=Index={index}\nPEPMASS=500\nEND IONS\n" for index in range(rows)]
    path.write_text("".join(spectra))


def _write_csv(path: Path, rows: int) -> None:
    values = ["title,sequence,score", *(f"Index={index},PEPTIDE,0.9" for index in range(rows))]
    path.write_text("\n".join(values) + "\n")


def _complete_cell(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, int]]:
    mgf_dir = tmp_path / "mgf"
    prediction_parent = tmp_path / "predictions" / "RNoVA"
    staged_dir = prediction_parent / promotion.STAGED_CELL
    canonical_dir = prediction_parent / promotion.CANONICAL_CELL
    mgf_dir.mkdir()
    staged_dir.mkdir(parents=True)
    counts = {species: index % 3 + 1 for index, species in enumerate(promotion.REGISTERED_SPECIES)}
    for species, rows in counts.items():
        _write_mgf(mgf_dir / f"{species}.mgf", rows)
        _write_csv(staged_dir / f"{species}.csv", rows)
    return mgf_dir, staged_dir, canonical_dir, counts


def test_promote_attests_all_files_then_renames_complete_directory(tmp_path: Path):
    mgf_dir, staged_dir, canonical_dir, counts = _complete_cell(tmp_path)

    manifest_path = promotion.promote_cell(mgf_dir, staged_dir, canonical_dir)

    assert not staged_dir.exists()
    assert manifest_path == canonical_dir / promotion.MANIFEST_NAME
    assert {path.name for path in canonical_dir.iterdir()} == {
        promotion.MANIFEST_NAME,
        *(f"{species}.csv" for species in promotion.REGISTERED_SPECIES),
    }
    manifest = json.loads(manifest_path.read_text())
    assert manifest["species"] == list(promotion.REGISTERED_SPECIES)
    assert manifest["total_prediction_rows"] == sum(counts.values())
    assert len(manifest["files"]) == len(promotion.REGISTERED_SPECIES) * 2
    for record in manifest["files"]:
        path = Path(record["path"])
        assert path.is_file()
        assert record["rows"] == counts[record["species"]]
        assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        if record["role"] == "prediction_csv":
            assert path.parent == canonical_dir.resolve()


@pytest.mark.parametrize("directory_kind", ["mgf", "csv"])
def test_missing_species_cannot_create_canonical_output(tmp_path: Path, directory_kind: str):
    mgf_dir, staged_dir, canonical_dir, _counts = _complete_cell(tmp_path)
    species = promotion.REGISTERED_SPECIES[-1]
    missing = mgf_dir / f"{species}.mgf" if directory_kind == "mgf" else staged_dir / f"{species}.csv"
    missing.unlink()

    with pytest.raises(ValueError, match="missing="):
        promotion.promote_cell(mgf_dir, staged_dir, canonical_dir)

    assert not canonical_dir.exists()
    assert staged_dir.is_dir()
    assert not (staged_dir / promotion.MANIFEST_NAME).exists()


def test_row_mismatch_cannot_create_canonical_output(tmp_path: Path):
    mgf_dir, staged_dir, canonical_dir, _counts = _complete_cell(tmp_path)
    species = promotion.REGISTERED_SPECIES[0]
    _write_csv(staged_dir / f"{species}.csv", 0)

    with pytest.raises(ValueError, match="prediction rows differ from authoritative MGF"):
        promotion.promote_cell(mgf_dir, staged_dir, canonical_dir)

    assert not canonical_dir.exists()
    assert staged_dir.is_dir()


@pytest.mark.parametrize("directory_kind", ["mgf", "csv"])
def test_symlinked_payload_is_refused(tmp_path: Path, directory_kind: str):
    mgf_dir, staged_dir, canonical_dir, _counts = _complete_cell(tmp_path)
    species = promotion.REGISTERED_SPECIES[0]
    if directory_kind == "mgf":
        payload = mgf_dir / f"{species}.mgf"
    else:
        payload = staged_dir / f"{species}.csv"
    target = tmp_path / f"real-{directory_kind}-{payload.name}"
    payload.rename(target)
    payload.symlink_to(target)

    with pytest.raises(ValueError, match="must not be a symlink"):
        promotion.promote_cell(mgf_dir, staged_dir, canonical_dir)

    assert not canonical_dir.exists()
    assert staged_dir.is_dir()


@pytest.mark.parametrize("directory_kind", ["mgf", "csv"])
def test_unexpected_payload_file_is_refused(tmp_path: Path, directory_kind: str):
    mgf_dir, staged_dir, canonical_dir, _counts = _complete_cell(tmp_path)
    unexpected = mgf_dir / "partial.mgf.tmp" if directory_kind == "mgf" else staged_dir / "partial.csv.tmp"
    unexpected.write_text("incomplete")

    with pytest.raises(ValueError, match=f"unexpected=.*{unexpected.name}"):
        promotion.promote_cell(mgf_dir, staged_dir, canonical_dir)

    assert not canonical_dir.exists()
    assert staged_dir.is_dir()


def test_launcher_targets_only_the_private_staging_cell():
    launcher = Path("experiments/benchmark/run_rnova_five_v083_mig.sbatch").read_text()

    assert f"readonly CELL={promotion.STAGED_CELL}" in launcher
    assert f"readonly CELL={promotion.CANONICAL_CELL}" not in launcher


def test_existing_canonical_directory_is_never_mutated(tmp_path: Path):
    mgf_dir, staged_dir, canonical_dir, _counts = _complete_cell(tmp_path)
    canonical_dir.mkdir()
    sentinel = canonical_dir / "existing.txt"
    sentinel.write_text("keep")

    with pytest.raises(FileExistsError, match="canonical destination already exists"):
        promotion.promote_cell(mgf_dir, staged_dir, canonical_dir)

    assert sentinel.read_text() == "keep"
    assert set(canonical_dir.iterdir()) == {sentinel}
    assert staged_dir.is_dir()


def test_rename_failure_removes_private_manifest_and_leaves_canonical_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    mgf_dir, staged_dir, canonical_dir, _counts = _complete_cell(tmp_path)

    def fail_rename(_source: Path, _destination: Path) -> None:
        raise OSError("injected rename failure")

    monkeypatch.setattr(promotion, "_rename_directory_noreplace", fail_rename)
    with pytest.raises(OSError, match="injected rename failure"):
        promotion.promote_cell(mgf_dir, staged_dir, canonical_dir)

    assert not canonical_dir.exists()
    assert staged_dir.is_dir()
    assert not (staged_dir / promotion.MANIFEST_NAME).exists()
    assert not any(path.name.startswith(f".{promotion.MANIFEST_NAME}.") for path in staged_dir.iterdir())


def test_unsupported_renameat2_uses_serialized_atomic_rename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "staged"
    destination = tmp_path / "canonical"
    source.mkdir()
    (source / "predictions.csv").write_text("complete")

    class UnsupportedRename:
        argtypes = None
        restype = None

        def __call__(self, *_args):
            return -1

    class UnsupportedLibc:
        renameat2 = UnsupportedRename()

    monkeypatch.setattr(promotion.ctypes, "CDLL", lambda *_args, **_kwargs: UnsupportedLibc())
    monkeypatch.setattr(promotion.ctypes, "get_errno", lambda: promotion.errno.EINVAL)

    promotion._rename_directory_noreplace(source, destination)

    assert not source.exists()
    assert (destination / "predictions.csv").read_text() == "complete"
    assert (tmp_path / ".canonical.publish.lock").is_file()

    replacement = tmp_path / "replacement"
    replacement.mkdir()
    (replacement / "predictions.csv").write_text("new")
    with pytest.raises(FileExistsError, match="canonical destination already exists"):
        promotion._rename_directory_noreplace(replacement, destination)

    assert (destination / "predictions.csv").read_text() == "complete"
    assert (replacement / "predictions.csv").read_text() == "new"
