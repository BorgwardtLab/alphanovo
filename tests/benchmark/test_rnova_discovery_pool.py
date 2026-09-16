import csv
import hashlib
import json
from pathlib import Path

import h5py
import pytest

from experiments.benchmark.rnova_discovery_pool import IDENTITY_FIELDS, build_pool


def _write_hdf(path: Path, identities: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as handle:
        group = handle.create_group("library/precursor_df")
        columns = (*IDENTITY_FIELDS, "spec_idx", "_spec_idx", "precursor_mz", "charge")
        for field in columns:
            if field in {"spec_idx", "_spec_idx"}:
                values = [identity.get(field, row_index) for row_index, identity in enumerate(identities)]
            elif field == "precursor_mz":
                values = [identity.get(field, 500.25) for identity in identities]
            elif field == "charge":
                values = [identity.get(field, 2) for identity in identities]
            else:
                values = [identity[field] for identity in identities if field in identity]
            if len(values) != len(identities):
                continue
            dtype = string_dtype if isinstance(values[0], str) else None
            group.create_dataset(field, data=values, dtype=dtype)


def _block(
    title: str,
    sequence: str,
    *,
    precursor_mz: str = "500.25",
    row_index: int = 0,
    charge: int = 2,
    rt: str = "12.5",
    peaks: tuple[str, ...] = ("100.0 10.0", "200.0 20.0"),
) -> str:
    return "\n".join(
        [
            "BEGIN IONS",
            f"TITLE={title}",
            f"SCANS={row_index}",
            f"PEPMASS={precursor_mz}",
            f"CHARGE={charge}+",
            f"RTINSECONDS={rt}",
            f"SEQ={sequence}",
            *peaks,
            "END IONS",
            "",
        ]
    )


def _write_cell(
    root: Path,
    strata: dict[str, tuple[list[dict[str, object]], list[str]]],
) -> None:
    manifest = []
    for stratum, (identities, blocks) in strata.items():
        _write_hdf(root / "hdf" / f"{stratum}.hdf", identities)
        mgf = root / "mgf" / f"{stratum}.mgf"
        mgf.parent.mkdir(parents=True, exist_ok=True)
        mgf.write_text("\n".join(blocks))
        manifest.append({"stratum": stratum, "built": True, "psms_emitted": len(blocks)})
    (root / "metadata.json").write_text(json.dumps({"schema_version": 1, "manifest": manifest}))


def _identity(raw_name: str, rt: float, observed_mz: float) -> dict[str, object]:
    return {
        "metadata_project_name": "project",
        "metadata_partition_name": "partition",
        "metadata_raw_name": raw_name,
        "rt": rt,
        "precursor_mz_observed": observed_mz,
    }


def test_build_pool_deduplicates_physical_spectra_and_preserves_mapping_order(tmp_path: Path) -> None:
    shared = _identity("raw_shared", 10.0, 500.2)
    unique = {**_identity("raw_unique", 20.0, 600.3), "precursor_mz": 600.35}
    cell = tmp_path / "cell"
    _write_cell(
        cell,
        {
            "z_stratum": ([shared], [_block("Index=0,SourceFile=z", "PEPTIDE", rt="10.0")]),
            "a_stratum": (
                [shared, unique],
                [
                    _block("Index=0,SourceFile=a", "OTHERLABEL", rt="10.0"),
                    _block("Index=1,SourceFile=a", "SEQUENCE", precursor_mz="600.35", row_index=1, rt="20.0"),
                ],
            ),
        },
    )

    output = tmp_path / "pool"
    build_pool(cell, output)

    with (output / "row_mapping.csv").open(newline="") as handle:
        mapping = list(csv.DictReader(handle))
    assert mapping == [
        {
            "stratum": "a_stratum",
            "row_index": "0",
            "pool_index": "0",
            "metadata_project_name": "project",
            "metadata_partition_name": "partition",
            "metadata_raw_name": "raw_shared",
            "rt": "10.0",
            "precursor_mz_observed": "500.2",
            "effective_pepmass": "500.25",
            "effective_charge": "2",
        },
        {
            "stratum": "a_stratum",
            "row_index": "1",
            "pool_index": "1",
            "metadata_project_name": "project",
            "metadata_partition_name": "partition",
            "metadata_raw_name": "raw_unique",
            "rt": "20.0",
            "precursor_mz_observed": "600.3",
            "effective_pepmass": "600.35",
            "effective_charge": "2",
        },
        {
            "stratum": "z_stratum",
            "row_index": "0",
            "pool_index": "0",
            "metadata_project_name": "project",
            "metadata_partition_name": "partition",
            "metadata_raw_name": "raw_shared",
            "rt": "10.0",
            "precursor_mz_observed": "500.2",
            "effective_pepmass": "500.25",
            "effective_charge": "2",
        },
    ]

    pooled = (output / "discovery_pool.mgf").read_text()
    assert pooled.count("BEGIN IONS") == 2
    assert "SEQ=" not in pooled
    assert "TITLE=Index=0,SourceFile=rnova_discovery_pool" in pooled
    assert "SCANS=0" in pooled
    assert "PEPMASS=500.25" in pooled
    assert "CHARGE=2+" in pooled
    assert "RTINSECONDS=10.0" in pooled
    assert "100.0 10.0" in pooled
    pool_indices = {int(line.removeprefix("SCANS=")) for line in pooled.splitlines() if line.startswith("SCANS=")}
    referenced_indices = {int(row["pool_index"]) for row in mapping}
    assert pool_indices == referenced_indices == set(range(len(pool_indices)))

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["identity_fields"] == list(IDENTITY_FIELDS)
    assert manifest["stratum_order"] == ["a_stratum", "z_stratum"]
    assert manifest["mapped_rows"] == 3
    assert manifest["physical_identities"] == 2
    assert manifest["effective_inputs"] == 2
    assert manifest["multi_hypothesis_physical_identities"] == 0
    assert manifest["duplicate_rows"] == 1
    assert manifest["per_stratum"]["a_stratum"] == {
        "effective_inputs": 2,
        "mapped_rows": 2,
        "physical_identities": 2,
    }
    assert manifest["producer"]["sha256"]
    assert manifest["policy"]["annotation_blindness"] == "sequence_annotation_blind"
    identity_lines = [
        '["project","partition","raw_shared",10.0,500.2]\n',
        '["project","partition","raw_unique",20.0,600.3]\n',
        '["project","partition","raw_shared",10.0,500.2]\n',
    ]
    expected_identity_hash = hashlib.sha256("".join(identity_lines).encode()).hexdigest()
    assert manifest["source_identity_order_sha256"] == expected_identity_hash
    assert set(manifest["outputs"]) == {"discovery_pool.mgf", "row_mapping.csv"}
    assert set(manifest["inputs"]) == {
        "metadata.json",
        "hdf/a_stratum.hdf",
        "hdf/z_stratum.hdf",
        "mgf/a_stratum.mgf",
        "mgf/z_stratum.mgf",
    }


def test_build_pool_preserves_distinct_precursor_hypotheses_for_one_physical_spectrum(tmp_path: Path) -> None:
    shared = _identity("raw", 10.0, 500.2)
    first = {**shared, "precursor_mz": 500.25}
    second = {**shared, "precursor_mz": 500.3}
    cell = tmp_path / "cell"
    _write_cell(
        cell,
        {
            "stratum": (
                [first, second],
                [
                    _block("Index=0,SourceFile=stratum", "PEPTIDE", rt="10.0"),
                    _block("Index=1,SourceFile=stratum", "OTHER", precursor_mz="500.3", row_index=1, rt="10.0"),
                ],
            )
        },
    )

    output = tmp_path / "pool"
    build_pool(cell, output)

    mapping = list(csv.DictReader((output / "row_mapping.csv").open(newline="")))
    assert [row["pool_index"] for row in mapping] == ["0", "1"]
    assert [row["effective_pepmass"] for row in mapping] == ["500.25", "500.3"]
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["physical_identities"] == 1
    assert manifest["effective_inputs"] == 2
    assert manifest["multi_hypothesis_physical_identities"] == 1


def test_build_pool_rejects_different_peaks_across_precursor_hypotheses(tmp_path: Path) -> None:
    shared = _identity("raw", 10.0, 500.2)
    first = {**shared, "precursor_mz": 500.25}
    second = {**shared, "precursor_mz": 500.3}
    cell = tmp_path / "cell"
    _write_cell(
        cell,
        {
            "stratum": (
                [first, second],
                [
                    _block("Index=0,SourceFile=stratum", "FIRST", rt="10.0"),
                    _block(
                        "Index=1,SourceFile=stratum",
                        "SECOND",
                        precursor_mz="500.3",
                        row_index=1,
                        rt="10.0",
                        peaks=("100.0 999.0",),
                    ),
                ],
            )
        },
    )

    with pytest.raises(ValueError, match="conflicting peaks for physical identity"):
        build_pool(cell, tmp_path / "pool")
    assert not (tmp_path / "pool.building").exists()


def test_build_pool_rejects_conflicting_payload_for_one_effective_input(tmp_path: Path) -> None:
    shared = _identity("raw", 10.0, 500.2)
    cell = tmp_path / "cell"
    _write_cell(
        cell,
        {
            "first": ([shared], [_block("Index=0,SourceFile=first", "PEPTIDE", rt="10.0")]),
            "second": (
                [shared],
                [_block("Index=0,SourceFile=second", "PEPTIDE", peaks=("100.0 999.0",), rt="10.0")],
            ),
        },
    )

    with pytest.raises(ValueError, match="conflicting spectral payload"):
        build_pool(cell, tmp_path / "pool")
    assert not (tmp_path / "pool.building").exists()


def test_build_pool_rejects_swapped_mgf_rows(tmp_path: Path) -> None:
    identities = [_identity("first", 12.5, 500.2), _identity("second", 12.5, 500.2)]
    cell = tmp_path / "cell"
    _write_cell(
        cell,
        {
            "stratum": (
                identities,
                [
                    _block("Index=1,SourceFile=stratum", "SECOND", row_index=1),
                    _block("Index=0,SourceFile=stratum", "FIRST"),
                ],
            )
        },
    )

    with pytest.raises(ValueError, match="TITLE index"):
        build_pool(cell, tmp_path / "pool")


def test_build_pool_rejects_hdf_mgf_precursor_mismatch(tmp_path: Path) -> None:
    identity = {**_identity("raw", 12.5, 500.2), "precursor_mz": 500.3}
    cell = tmp_path / "cell"
    _write_cell(cell, {"stratum": ([identity], [_block("Index=0,SourceFile=stratum", "PEPTIDE")])})

    with pytest.raises(ValueError, match="PEPMASS"):
        build_pool(cell, tmp_path / "pool")


def test_build_pool_rejects_hdf_row_index_mismatch(tmp_path: Path) -> None:
    identity = {**_identity("raw", 12.5, 500.2), "spec_idx": 4}
    cell = tmp_path / "cell"
    _write_cell(cell, {"stratum": ([identity], [_block("Index=0,SourceFile=stratum", "PEPTIDE")])})

    with pytest.raises(ValueError, match="spec_idx/_spec_idx"):
        build_pool(cell, tmp_path / "pool")


def test_build_pool_rejects_missing_source_identity_field(tmp_path: Path) -> None:
    incomplete = _identity("raw", 10.0, 500.2)
    incomplete.pop("metadata_partition_name")
    cell = tmp_path / "cell"
    _write_cell(
        cell,
        {"stratum": ([incomplete], [_block("Index=0,SourceFile=stratum", "PEPTIDE", rt="10.0")])},
    )

    with pytest.raises(ValueError, match="metadata_partition_name"):
        build_pool(cell, tmp_path / "pool")
