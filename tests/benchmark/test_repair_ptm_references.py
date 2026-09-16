import hashlib
import json
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pytest
from alphabase.peptide.precursor import get_mod_seq_charge_hash, get_mod_seq_hash
from typer.testing import CliRunner

from alphanovo.utils.arrow_splits import write_arrow_stream
from experiments.benchmark import repair_ptm_references
from experiments.benchmark.repair_ptm_references import app, publish_repair, repair_table_annotations, stage_repair


def _annotation_table(rows: list[tuple[str, str, str, int]]) -> pa.Table:
    sequence = [row[0] for row in rows]
    mods = [row[1] for row in rows]
    sites = [row[2] for row in rows]
    charge = [row[3] for row in rows]
    return pa.table(
        {
            "sequence": sequence,
            "mods": mods,
            "mod_sites": sites,
            "charge": charge,
            "mod_seq_hash": [get_mod_seq_hash(*row[:3]) for row in rows],
            "mod_seq_charge_hash": [get_mod_seq_charge_hash(*row) for row in rows],
        }
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_arrow(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_arrow_stream(path, table)


def _reference_table(sequence: str, mods: str, site: str, *, project: str, precursor_mz: float) -> pa.Table:
    charge = 2
    return pa.table(
        {
            "sequence": [sequence],
            "mods": [mods],
            "mod_sites": [site],
            "charge": [charge],
            "precursor_mz": [precursor_mz],
            "rt": [12.5],
            "metadata_project_name": [project],
            "metadata_partition_name": ["validation"],
            "metadata_raw_name": [f"{project}.raw"],
            "spec_idx": [0],
            "_spec_idx": [0],
            "mod_seq_hash": [get_mod_seq_hash(sequence, mods, site)],
            "mod_seq_charge_hash": [get_mod_seq_charge_hash(sequence, mods, site, charge)],
            "mzs": [[100.0, 200.0]],
            "intensities": [[10.0, 20.0]],
        }
    )


def _write_hdf(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = table.to_pylist()[0]
    with h5py.File(path, "w") as handle:
        library = handle.create_group("library")
        precursor = library.create_group("precursor_df")
        for name in table.column_names:
            if name in {"mzs", "intensities"}:
                continue
            value = row[name]
            if isinstance(value, str):
                precursor.create_dataset(name, data=np.asarray([value], dtype=object), dtype=h5py.string_dtype())
            elif name in {"mod_seq_hash", "mod_seq_charge_hash"}:
                precursor.create_dataset(name, data=np.asarray([value], dtype=np.uint64))
            else:
                precursor.create_dataset(name, data=np.asarray([value]))
        precursor.create_dataset("flat_frag_start_idx", data=np.asarray([0], dtype=np.int64))
        precursor.create_dataset("flat_frag_stop_idx", data=np.asarray([2], dtype=np.int64))
        fragment = library.create_group("fragment_df")
        fragment.create_dataset("mz", data=np.asarray(row["mzs"], dtype=np.float32))
        fragment.create_dataset("intensity", data=np.asarray(row["intensities"], dtype=np.float32))
        fragment.create_dataset("sentinel", data=np.asarray([7, 11], dtype=np.int16))


def _with_source_hashes(curated: pa.Table, source: pa.Table) -> pa.Table:
    for name in ("mod_seq_hash", "mod_seq_charge_hash"):
        index = curated.schema.get_field_index(name)
        curated = curated.set_column(index, name, source.column(name))
    return curated


def _make_cell(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source"
    cell = tmp_path / "cell"
    source.mkdir()
    pyro_source = _reference_table(
        "EPEPTIDE",
        "Glu->pyro-Glu@E^Any_N-term",
        "1",
        project="project_e",
        precursor_mz=456.203272966621,
    )
    pyro_curated = _with_source_hashes(
        _reference_table(
            "EPEPTIDE",
            "Gln->pyro-Glu@Q^Any_N-term",
            "1",
            project="project_e",
            precursor_mz=456.203272966621,
        ),
        pyro_source,
    )
    records = {
        "pyro": (pyro_curated, pyro_source),
        "internal_m": (
            _reference_table(
                "AMGIR",
                "Met->Hse@M^Any_C-term",
                "2",
                project="project_m",
                precursor_mz=300.25,
            ),
            _reference_table(
                "AMGIR",
                "Met->Hse@M^Any_C-term",
                "2",
                project="project_m",
                precursor_mz=300.25,
            ),
        ),
        "valid_hse": (
            _reference_table(
                "PEPTIDEM",
                "Met->Hse@M^Any_C-term",
                "8",
                project="project_terminal",
                precursor_mz=500.5,
            ),
            _reference_table(
                "PEPTIDEM",
                "Met->Hse@M^Any_C-term",
                "8",
                project="project_terminal",
                precursor_mz=500.5,
            ),
        ),
    }
    source_table = pa.concat_tables([source_table for _, source_table in records.values()])
    _write_arrow(source / "data-00000-of-00001.arrow", source_table)

    manifest = []
    for slug, (curated, _) in records.items():
        arrow_path = cell / "arrow" / slug / "data-00000-of-00001.arrow"
        hdf_path = cell / "hdf" / f"{slug}.hdf"
        mgf_path = cell / "mgf" / f"{slug}.mgf"
        _write_arrow(arrow_path, curated)
        _write_hdf(hdf_path, curated)
        mgf_path.parent.mkdir(parents=True, exist_ok=True)
        mgf_path.write_bytes(f"unchanged-{slug}\n".encode())
        manifest.append(
            {
                "stratum": slug,
                "hdf_sha256": _sha256(hdf_path),
                "mgf_sha256": _sha256(mgf_path),
            }
        )
    (cell / "manifest.csv").write_bytes(b"stable manifest\n")
    (cell / "metadata.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": str(source),
                "isobaric_merges": {
                    "Glu->pyro-Glu@E^Any_N-term": "Gln->pyro-Glu@Q^Any_N-term",
                },
                "manifest": [{**row, "built": True} for row in manifest],
            }
        )
    )
    return cell, source


def _archive_cell(cell: Path, path: Path) -> Path:
    with tarfile.open(path, "w") as archive:
        archive.add(cell, arcname=cell.name)
    return path


def test_repair_preserves_supported_reference_chemistry_and_recalculates_hashes() -> None:
    table = _annotation_table(
        [
            ("EPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "1", 2),
            ("AMGIMNSFVNDIFER", "Met->Hse@M^Any_C-term", "5", 3),
            ("PEPTIDEM", "Met->Hse@M^Any_C-term", "8", 2),
            ("QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "1", 2),
        ]
    )

    repaired, patches = repair_table_annotations(table, "example")

    assert repaired.column("mods").to_pylist() == [
        "Glu->pyro-Glu@E^Any_N-term",
        "MassShift:-29.992806@M",
        "Met->Hse@M^Any_C-term",
        "Gln->pyro-Glu@Q^Any_N-term",
    ]
    assert repaired.column("mod_sites").to_pylist() == ["1", "5", "8", "1"]
    assert [patch.reason for patch in patches] == ["restore_e_pyro", "retain_internal_m_mass_shift"]
    assert [patch.row for patch in patches] == [0, 1]
    assert repaired.column("mod_seq_hash").to_pylist() == [
        int(get_mod_seq_hash("EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term", "1")),
        int(get_mod_seq_hash("AMGIMNSFVNDIFER", "MassShift:-29.992806@M", "5")),
        int(get_mod_seq_hash("PEPTIDEM", "Met->Hse@M^Any_C-term", "8")),
        int(get_mod_seq_hash("QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "1")),
    ]
    assert repaired.column("mod_seq_charge_hash").to_pylist() == [
        int(get_mod_seq_charge_hash("EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term", "1", 2)),
        int(get_mod_seq_charge_hash("AMGIMNSFVNDIFER", "MassShift:-29.992806@M", "5", 3)),
        int(get_mod_seq_charge_hash("PEPTIDEM", "Met->Hse@M^Any_C-term", "8", 2)),
        int(get_mod_seq_charge_hash("QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "1", 2)),
    ]


def test_repair_defers_old_hash_validation_to_original_source_evidence() -> None:
    table = _annotation_table([("EPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "1", 2)])
    source_mods = "Glu->pyro-Glu@E^Any_N-term"
    table = table.set_column(
        table.schema.get_field_index("mod_seq_hash"),
        "mod_seq_hash",
        pa.array([get_mod_seq_hash("EPEPTIDE", source_mods, "1")], type=pa.uint64()),
    ).set_column(
        table.schema.get_field_index("mod_seq_charge_hash"),
        "mod_seq_charge_hash",
        pa.array([get_mod_seq_charge_hash("EPEPTIDE", source_mods, "1", 2)], type=pa.uint64()),
    )

    repaired, patches = repair_table_annotations(table, "pyro")

    assert repaired.column("mods").to_pylist() == [source_mods]
    assert patches[0].old_mod_seq_hash == int(get_mod_seq_hash("EPEPTIDE", source_mods, "1"))


@pytest.mark.parametrize(
    ("sequence", "mods", "sites"),
    [
        ("EPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "2"),
        ("AAGAA", "Met->Hse@M^Any_C-term", "3"),
    ],
)
def test_repair_rejects_wrong_sites(sequence: str, mods: str, sites: str) -> None:
    table = _annotation_table([(sequence, mods, sites, 2)])

    with pytest.raises(ValueError, match="reference modification"):
        repair_table_annotations(table, "example")


def test_stage_repairs_only_derived_annotations_with_source_evidence(tmp_path: Path) -> None:
    cell, source = _make_cell(tmp_path)
    output = tmp_path / "staged"
    original_manifest = (cell / "manifest.csv").read_bytes()
    original_mgf = {path.name: path.read_bytes() for path in (cell / "mgf").glob("*.mgf")}

    report_path = stage_repair(cell, output, expected_pyro=1, expected_internal_m=1)

    assert report_path == output / "reference_repair.json"
    report = json.loads(report_path.read_text())
    assert report["counts"] == {"restore_e_pyro": 1, "retain_internal_m_mass_shift": 1}
    assert [(patch["stratum"], patch["row"]) for patch in report["patches"]] == [
        ("internal_m", 0),
        ("pyro", 0),
    ]
    assert all(patch["source"]["shard"] == "data-00000-of-00001.arrow" for patch in report["patches"])
    assert {patch["source"]["row"] for patch in report["patches"]} == {0, 1}
    assert report["source_root"] == str(source.resolve())
    producer_path = Path(repair_table_annotations.__code__.co_filename).resolve()
    assert report["producer"] == {"path": str(producer_path), "sha256": _sha256(producer_path)}
    assert report["unchanged"]["manifest.csv"] == _sha256(cell / "manifest.csv")
    assert set(report["unchanged"]["mgf"]) == {"internal_m", "pyro"}

    with pa.memory_map(str(output / "arrow" / "pyro" / "data-00000-of-00001.arrow"), "rb") as handle:
        repaired_pyro = pa.ipc.open_stream(handle).read_all()
    assert repaired_pyro.column("mods").to_pylist() == ["Glu->pyro-Glu@E^Any_N-term"]
    with pa.memory_map(str(output / "arrow" / "internal_m" / "data-00000-of-00001.arrow"), "rb") as handle:
        repaired_internal_m = pa.ipc.open_stream(handle).read_all()
    assert repaired_internal_m.column("mods").to_pylist() == ["MassShift:-29.992806@M"]
    assert not (output / "arrow" / "valid_hse").exists()
    assert (cell / "manifest.csv").read_bytes() == original_manifest
    assert {path.name: path.read_bytes() for path in (cell / "mgf").glob("*.mgf")} == original_mgf

    staged_metadata = json.loads((output / "metadata.json").read_text())
    by_stratum = {row["stratum"]: row for row in staged_metadata["manifest"]}
    assert by_stratum["pyro"]["hdf_sha256"] == _sha256(output / "hdf" / "pyro.hdf")
    assert by_stratum["internal_m"]["hdf_sha256"] == _sha256(output / "hdf" / "internal_m.hdf")
    assert by_stratum["valid_hse"]["hdf_sha256"] == _sha256(cell / "hdf" / "valid_hse.hdf")
    assert {row["stratum"]: row["mgf_sha256"] for row in staged_metadata["manifest"]} == {
        row["stratum"]: _sha256(cell / "mgf" / f"{row['stratum']}.mgf") for row in staged_metadata["manifest"]
    }

    with h5py.File(cell / "hdf" / "pyro.hdf", "r") as before, h5py.File(output / "hdf" / "pyro.hdf", "r") as after:
        np.testing.assert_array_equal(
            before["library/fragment_df/sentinel"][:],
            after["library/fragment_df/sentinel"][:],
        )
        assert after["library/precursor_df/mods"][0].decode() == "Glu->pyro-Glu@E^Any_N-term"


def test_stage_rejects_unexpected_repair_counts(tmp_path: Path) -> None:
    cell, _ = _make_cell(tmp_path)

    with pytest.raises(ValueError, match="repair counts"):
        stage_repair(cell, tmp_path / "staged", expected_pyro=2, expected_internal_m=1)


def test_stage_requires_artifacts_to_match_the_active_manifest(tmp_path: Path) -> None:
    cell, _ = _make_cell(tmp_path)
    extra = cell / "arrow" / "unregistered" / "data-00000-of-00001.arrow"
    extra.parent.mkdir()
    shutil_source = cell / "arrow" / "valid_hse" / "data-00000-of-00001.arrow"
    extra.write_bytes(shutil_source.read_bytes())

    with pytest.raises(ValueError, match="active manifest artifact roster"):
        stage_repair(cell, tmp_path / "staged", expected_pyro=1, expected_internal_m=1)


def test_stage_allows_metadata_declared_unbuilt_arrow_remnants(tmp_path: Path) -> None:
    cell, _ = _make_cell(tmp_path)
    metadata_path = cell / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    source = cell / "arrow" / "valid_hse" / "data-00000-of-00001.arrow"
    for stratum in ("unbuilt_a", "unbuilt_b"):
        destination = cell / "arrow" / stratum / "data-00000-of-00001.arrow"
        destination.parent.mkdir()
        destination.write_bytes(source.read_bytes())
        metadata["manifest"].append({"stratum": stratum, "built": False})
    metadata_path.write_text(json.dumps(metadata))

    staged = tmp_path / "staged"
    report = stage_repair(cell, staged, expected_pyro=1, expected_internal_m=1)

    assert report == staged / "reference_repair.json"
    assert not (staged / "arrow" / "unbuilt_a").exists()
    assert not (staged / "arrow" / "unbuilt_b").exists()


def test_publish_rejects_an_input_changed_after_staging(tmp_path: Path) -> None:
    cell, _ = _make_cell(tmp_path)
    backup = _archive_cell(cell, tmp_path / "previous.tar")
    staged = tmp_path / "staged"
    stage_repair(cell, staged, expected_pyro=1, expected_internal_m=1)
    arrow_path = cell / "arrow" / "pyro" / "data-00000-of-00001.arrow"
    arrow_path.write_bytes(arrow_path.read_bytes() + b"stale")

    with pytest.raises(ValueError, match="changed since staging"):
        publish_repair(cell, staged, backup)

    assert not (cell / "reference_repair.json").exists()


def test_publish_requires_backup_members_to_match_affected_originals(tmp_path: Path) -> None:
    cell, _ = _make_cell(tmp_path)
    staged = tmp_path / "staged"
    stage_repair(cell, staged, expected_pyro=1, expected_internal_m=1)
    wrong_backup_root = tmp_path / "wrong"
    wrong_backup_root.mkdir()
    (wrong_backup_root / "metadata.json").write_text("wrong")
    backup = tmp_path / "wrong.tar"
    with tarfile.open(backup, "w") as archive:
        archive.add(wrong_backup_root, arcname=cell.name)

    with pytest.raises(ValueError, match="backup"):
        publish_repair(cell, staged, backup)

    assert not (cell / "reference_repair.json").exists()


def test_publish_rechecks_inputs_after_scanning_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cell, _ = _make_cell(tmp_path)
    backup = _archive_cell(cell, tmp_path / "previous.tar")
    staged = tmp_path / "staged"
    stage_repair(cell, staged, expected_pyro=1, expected_internal_m=1)
    arrow_path = cell / "arrow" / "pyro" / "data-00000-of-00001.arrow"
    require_backup = repair_ptm_references._require_backup

    def mutate_after_backup(archive: Path, expected: dict[str, str]) -> None:
        require_backup(archive, expected)
        arrow_path.write_bytes(arrow_path.read_bytes() + b"late mutation")

    monkeypatch.setattr(repair_ptm_references, "_require_backup", mutate_after_backup)

    with pytest.raises(ValueError, match="changed since staging"):
        publish_repair(cell, staged, backup)

    assert not (cell / "reference_repair.json").exists()


def test_failed_rollback_preserves_transaction_material(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cell, _ = _make_cell(tmp_path)
    backup = _archive_cell(cell, tmp_path / "previous.tar")
    staged = tmp_path / "staged"
    stage_repair(cell, staged, expected_pyro=1, expected_internal_m=1)
    install_file = repair_ptm_references._install_publication_file
    calls = 0

    def fail_second_install(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected install failure")
        return install_file(*args)

    def fail_rollback(*args) -> None:
        raise OSError("injected rollback failure")

    monkeypatch.setattr(repair_ptm_references, "_install_publication_file", fail_second_install)
    monkeypatch.setattr(repair_ptm_references, "_restore_publication", fail_rollback)

    with pytest.raises(OSError, match="rollback failure"):
        publish_repair(cell, staged, backup)

    assert (cell / ".reference-repair-transaction").is_dir()


def test_failed_local_restore_preserves_the_uninstalled_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cell, _ = _make_cell(tmp_path)
    backup = _archive_cell(cell, tmp_path / "previous.tar")
    staged = tmp_path / "staged"
    stage_repair(cell, staged, expected_pyro=1, expected_internal_m=1)
    relative = Path("arrow/internal_m/data-00000-of-00001.arrow")
    target = cell / relative
    original = target.read_bytes()
    transaction = cell / ".reference-repair-transaction"
    incoming = transaction / "new" / relative
    rollback = transaction / "rollback" / relative
    replace = Path.replace
    restore_attempts = 0

    def fail_incoming_and_local_restore(source: Path, destination: Path) -> Path:
        nonlocal restore_attempts
        if source == incoming and destination == target:
            raise OSError("injected incoming failure")
        if source == rollback and destination == target:
            restore_attempts += 1
            if restore_attempts == 1:
                raise OSError("injected local restore failure")
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", fail_incoming_and_local_restore)

    with pytest.raises(OSError, match="local restore failure"):
        publish_repair(cell, staged, backup)

    assert target.read_bytes() == original
    assert transaction.is_dir()


def test_publish_installs_only_attested_references_and_metadata(tmp_path: Path) -> None:
    cell, _ = _make_cell(tmp_path)
    backup = _archive_cell(cell, tmp_path / "previous.tar")
    staged = tmp_path / "staged"
    original_manifest = (cell / "manifest.csv").read_bytes()
    original_mgf = {path.name: path.read_bytes() for path in (cell / "mgf").glob("*.mgf")}
    valid_arrow_hash = _sha256(cell / "arrow" / "valid_hse" / "data-00000-of-00001.arrow")
    valid_hdf_hash = _sha256(cell / "hdf" / "valid_hse.hdf")
    stage_repair(cell, staged, expected_pyro=1, expected_internal_m=1)

    published = publish_repair(cell, staged, backup)

    assert published == cell / "reference_repair.json"
    assert published.read_bytes() == (staged / "reference_repair.json").read_bytes()
    assert (cell / "manifest.csv").read_bytes() == original_manifest
    assert {path.name: path.read_bytes() for path in (cell / "mgf").glob("*.mgf")} == original_mgf
    assert _sha256(cell / "arrow" / "valid_hse" / "data-00000-of-00001.arrow") == valid_arrow_hash
    assert _sha256(cell / "hdf" / "valid_hse.hdf") == valid_hdf_hash
    with pa.memory_map(str(cell / "arrow" / "pyro" / "data-00000-of-00001.arrow"), "rb") as handle:
        repaired = pa.ipc.open_stream(handle).read_all()
    assert repaired.column("mods").to_pylist() == ["Glu->pyro-Glu@E^Any_N-term"]
    metadata = json.loads((cell / "metadata.json").read_text())
    assert metadata["reference_repair"]["counts"] == {
        "restore_e_pyro": 1,
        "retain_internal_m_mass_shift": 1,
    }


def test_typer_stage_and_publish_commands_run_the_verified_flow(tmp_path: Path) -> None:
    cell, _ = _make_cell(tmp_path)
    backup = _archive_cell(cell, tmp_path / "previous.tar")
    staged = tmp_path / "staged"
    runner = CliRunner()

    staged_result = runner.invoke(
        app,
        [
            "stage",
            str(cell),
            str(staged),
            "--expected-pyro",
            "1",
            "--expected-internal-m",
            "1",
        ],
    )
    assert staged_result.exit_code == 0, staged_result.output
    published_result = runner.invoke(app, ["publish", str(cell), str(staged), str(backup)])
    assert published_result.exit_code == 0, published_result.output
    assert (cell / "reference_repair.json").is_file()
