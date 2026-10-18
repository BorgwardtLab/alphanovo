import json
from io import StringIO
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest
from pyarrow import ipc

import experiments.benchmark.build_five_v083_deleaked as builder
from experiments.benchmark.build_five_v083_deleaked import SpeciesCellPaths, build_species_cell


def _write_arrow(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _row(
    spec_idx: int,
    sequence: str,
    precursor_mz: float,
    peaks: list[tuple[float, float]],
    *,
    mods: str = "",
    mod_sites: str = "",
) -> dict:
    return {
        "spec_idx": spec_idx,
        "sequence": sequence,
        "mods": mods,
        "mod_sites": mod_sites,
        "charge": 2,
        "charge_observed": 2,
        "precursor_mz": precursor_mz,
        "precursor_mz_observed": precursor_mz + 0.25,
        "rt": 12.5,
        "mzs": [mz for mz, _ in peaks],
        "intensities": [intensity for _, intensity in peaks],
    }


def _mgf_block(index: int, sequence: str, precursor_mz: float, peaks: list[tuple[float, float]]) -> str:
    peak_lines = "".join(f"{mz} {intensity}\n" for mz, intensity in peaks)
    return (
        "BEGIN IONS\n"
        f"TITLE=Index={index},SourceFile=Test_species\n"
        f"PEPMASS={precursor_mz}\n"
        "CHARGE=2+\n"
        "RTINSECONDS=12.5\n"
        f"SEQ={sequence}\n"
        f"{peak_lines}"
        "END IONS\n\n"
    )


def _paths(tmp_path: Path, source_mgf: Path, source_arrow: Path) -> SpeciesCellPaths:
    return SpeciesCellPaths(
        source_mgf,
        source_arrow,
        tmp_path / "out" / "Test_species.mgf",
        tmp_path / "out" / "data-00000-of-00001.arrow",
        tmp_path / "out" / "manifest.csv",
        tmp_path / "out" / "missing.mgf",
        tmp_path / "out" / "missing.csv",
    )


def test_species_uses_acquisition_charge_for_both_model_formats(tmp_path: Path):
    peaks = [(100.0, 10.0)]
    source_mgf = tmp_path / "source.mgf"
    source_mgf.write_text(_mgf_block(0, "OLD", 500.0, peaks))
    source_arrow = tmp_path / "source.arrow"
    row = {**_row(1, "PEPTIDE", 500.0, peaks), "charge_observed": 3}
    _write_arrow(source_arrow, [row])
    paths = _paths(tmp_path, source_mgf, source_arrow)
    build_species_cell("Test_species", paths)
    with paths.output_arrow.open("rb") as handle:
        table = ipc.open_stream(handle).read_all()
    assert table["charge"].to_pylist() == [3]
    assert table["charge_observed"].to_pylist() == [3]
    assert "CHARGE=3+" in paths.output_mgf.read_text()
    assert "CHARGE=2+" not in paths.output_mgf.read_text()
    assert "RTINSECONDS=750.0\n" in paths.output_mgf.read_text()


@pytest.mark.parametrize("charge", [None, -1, 2.5, float("nan")])
def test_species_refuses_missing_or_invalid_acquisition_charge(tmp_path: Path, charge):
    source_mgf = tmp_path / "source.mgf"
    source_mgf.write_text(_mgf_block(0, "OLD", 500.0, [(100.0, 10.0)]))
    source_arrow = tmp_path / "source.arrow"
    _write_arrow(source_arrow, [{**_row(1, "PEPTIDE", 500.0, [(100.0, 10.0)]), "charge_observed": charge}])
    paths = _paths(tmp_path, source_mgf, source_arrow)
    with pytest.raises(ValueError, match="charge_observed must be a nonnegative integer"):
        build_species_cell("Test_species", paths)
    assert not paths.output_mgf.exists()


def test_build_species_cell_uses_source_order_and_arrow_annotations(tmp_path: Path):
    peaks_a = [(100.0, 10.0), (200.0, 20.0)]
    peaks_b = [(110.0, 11.0), (210.0, 21.0)]
    peaks_c = [(120.0, 12.0), (220.0, 22.0)]
    source_mgf = tmp_path / "source.mgf"
    source_mgf.write_text(
        _mgf_block(0, "OUTDATED", 500.0, peaks_a)
        + _mgf_block(1, "SKIPME", 600.0, peaks_b)
        + _mgf_block(2, "ALSOOUTDATED", 700.0, peaks_c)
    )
    source_arrow = tmp_path / "source.arrow"
    _write_arrow(
        source_arrow,
        [
            _row(30, "ANOTHER", 700.0, peaks_c),
            _row(10, "PEMPTIDE", 500.0, peaks_a, mods="Oxidation@M", mod_sites="3"),
        ],
    )
    paths = _paths(tmp_path, source_mgf, source_arrow)

    result = build_species_cell("Test_species", paths)

    with paths.output_arrow.open("rb") as handle:
        output_table = ipc.open_stream(handle).read_all()
    manifest = pd.read_csv(paths.manifest_path)
    output_text = paths.output_mgf.read_text()
    assert result.source_rows == 3
    assert result.retained_rows == 2
    assert result.source_matched_rows == 2
    assert result.arrow_only_rows == 0
    assert output_table["sequence"].to_pylist() == ["PEMPTIDE", "ANOTHER"]
    assert manifest["retained"].tolist() == [True, False, True]
    assert manifest["source_mgf_row"].tolist() == [0, 1, 2]
    assert manifest["target_mgf_row"].tolist()[::2] == [0.0, 1.0]
    assert manifest["target_arrow_row"].tolist()[::2] == [1.0, 0.0]
    assert manifest.loc[manifest["retained"], "precursor_mz_observed"].tolist() == [500.25, 700.25]
    assert pd.isna(manifest["precursor_mz_observed"].iloc[1])
    assert "PEPMASS=500.25\n" in output_text
    assert "PEPMASS=700.25\n" in output_text
    assert "PEPMASS=500.0\n" not in output_text
    assert "SEQ=PEM+15.995PTIDE" in output_text
    assert "OUTDATED" not in output_text
    assert output_text.index("SEQ=PEM+15.995PTIDE") < output_text.index("SEQ=ANOTHER")
    assert paths.missing_mgf.read_text() == ""
    missing_manifest = pd.read_csv(paths.missing_manifest_path)
    assert missing_manifest.empty
    assert tuple(missing_manifest.columns) == builder._MANIFEST_COLUMNS


def test_species_mgf_spectral_payload_is_invariant_to_reference_labels() -> None:
    reference = _row(1, "PEMPTIDE", 500.0, [(100.0, 10.0)], mods="Oxidation@M", mod_sites="3")
    relabelled = {**reference, "sequence": "ANOTHER", "mods": "", "mod_sites": "", "precursor_mz": 900.0}
    original_mgf, relabelled_mgf = StringIO(), StringIO()

    builder._write_mgf_spectrum(original_mgf, reference, "Test_species", 0)
    builder._write_mgf_spectrum(relabelled_mgf, relabelled, "Test_species", 0)

    original_payload = [line for line in original_mgf.getvalue().splitlines() if not line.startswith("SEQ=")]
    relabelled_payload = [line for line in relabelled_mgf.getvalue().splitlines() if not line.startswith("SEQ=")]
    assert original_payload == relabelled_payload
    assert "PEPMASS=500.25" in original_payload


@pytest.mark.parametrize("observed_mz", [None, float("nan"), float("inf"), 0.0, -1.0])
def test_species_builder_rejects_invalid_observed_precursor(tmp_path: Path, observed_mz: float | None) -> None:
    source_mgf = tmp_path / "source.mgf"
    source_mgf.write_text(_mgf_block(0, "PEPTIDE", 500.0, [(100.0, 10.0)]))
    reference = {**_row(1, "PEPTIDE", 500.0, [(100.0, 10.0)]), "precursor_mz_observed": observed_mz}
    source_arrow = tmp_path / "source.arrow"
    _write_arrow(source_arrow, [reference])
    paths = _paths(tmp_path, source_mgf, source_arrow)

    with pytest.raises(ValueError, match="precursor_mz_observed must be finite and positive"):
        build_species_cell("Test_species", paths)

    assert not paths.output_mgf.exists()


def test_species_builder_requires_observed_precursor(tmp_path: Path) -> None:
    reference = _row(1, "PEPTIDE", 500.0, [(100.0, 10.0)])
    reference.pop("precursor_mz_observed")
    source_arrow = tmp_path / "source.arrow"
    _write_arrow(source_arrow, [reference])
    paths = _paths(tmp_path, tmp_path / "source.mgf", source_arrow)

    with pytest.raises(ValueError, match="missing required columns.*precursor_mz_observed"):
        build_species_cell("Test_species", paths)

    assert not paths.output_mgf.exists()


def test_build_species_cell_appends_arrow_only_spectra(tmp_path: Path):
    matched_peaks = [(100.0, 10.0)]
    first_missing_peaks = [(120.0, 12.0), (220.0, 22.0)]
    second_missing_peaks = [(130.0, 13.0)]
    source_mgf = tmp_path / "source.mgf"
    source_mgf.write_text(
        _mgf_block(0, "DISCARDED", 600.0, [(110.0, 11.0)]) + _mgf_block(1, "OLDMATCH", 500.0, matched_peaks)
    )
    source_arrow = tmp_path / "source.arrow"
    _write_arrow(
        source_arrow,
        [
            _row(20, "MISSING", 700.0, first_missing_peaks, mods="Oxidation@M", mod_sites="1"),
            _row(10, "MATCHED", 500.0, matched_peaks),
            _row(30, "SECOND", 800.0, second_missing_peaks),
        ],
    )
    paths = _paths(tmp_path, source_mgf, source_arrow)

    result = build_species_cell("Test_species", paths)

    with paths.output_arrow.open("rb") as handle:
        output_table = ipc.open_stream(handle).read_all()
    manifest = pd.read_csv(paths.manifest_path)
    missing_manifest = pd.read_csv(paths.missing_manifest_path)
    full_text = paths.output_mgf.read_text()
    missing_text = paths.missing_mgf.read_text()
    assert result.source_rows == 2
    assert result.retained_rows == 3
    assert result.source_matched_rows == 1
    assert result.arrow_only_rows == 2
    assert output_table["sequence"].to_pylist() == ["MATCHED", "MISSING", "SECOND"]
    assert manifest["retained"].tolist() == [False, True, True, True]
    assert manifest["mgf_row"].tolist()[:2] == [0.0, 1.0]
    assert pd.isna(manifest["mgf_row"].iloc[2])
    assert pd.isna(manifest["source_mgf_row"].iloc[2])
    assert manifest["target_mgf_row"].tolist()[1:] == [0.0, 1.0, 2.0]
    assert manifest["target_arrow_row"].tolist()[1:] == [1.0, 0.0, 2.0]
    assert missing_manifest["mgf_row"].tolist() == [0, 1]
    assert missing_manifest["scan"].tolist() == [0, 1]
    assert missing_manifest["title"].tolist() == [
        "Index=0,SourceFile=Test_species",
        "Index=1,SourceFile=Test_species",
    ]
    assert missing_manifest["target_mgf_row"].tolist() == [1, 2]
    assert missing_manifest["target_arrow_row"].tolist() == [0, 2]
    assert missing_manifest["sequence"].tolist() == ["MISSING", "SECOND"]
    assert full_text.index("SEQ=MATCHED") < full_text.index("SEQ=M+15.995ISSING") < full_text.index("SEQ=SECOND")
    assert "TITLE=Index=0,SourceFile=Test_species" in missing_text
    assert "TITLE=Index=1,SourceFile=Test_species" in missing_text
    assert "SEQ=M+15.995ISSING" in missing_text
    assert "120.0 12.0" in missing_text
    assert missing_text.index("SEQ=M+15.995ISSING") < missing_text.index("SEQ=SECOND")
    assert "SEQ=MATCHED" not in missing_text


def test_build_species_cell_rejects_missing_source_mgf(tmp_path: Path):
    source_arrow = tmp_path / "source.arrow"
    _write_arrow(source_arrow, [_row(1, "PEPTIDE", 500.0, [(100.0, 10.0)])])
    paths = _paths(tmp_path, tmp_path / "missing.mgf", source_arrow)

    with pytest.raises(FileNotFoundError):
        build_species_cell("Test_species", paths)

    assert not paths.output_mgf.exists()
    assert not paths.missing_mgf.exists()
    assert not paths.missing_manifest_path.exists()


def test_build_species_cell_preserves_repeated_target_acquisitions(tmp_path: Path):
    source_mgf = tmp_path / "source.mgf"
    block = _mgf_block(0, "OUTDATED", 500.0, [(100.0, 10.0)])
    source_mgf.write_text(block + block.replace("Index=0", "Index=1"))
    source_arrow = tmp_path / "source.arrow"
    duplicate = _row(1, "FIRST", 500.0, [(100.0, 10.0)])
    _write_arrow(source_arrow, [duplicate, {**duplicate, "spec_idx": 2, "sequence": "SECOND"}])

    paths = _paths(tmp_path, source_mgf, source_arrow)
    result = build_species_cell("Test_species", paths)

    assert result.retained_rows == 2
    assert result.source_matched_rows == 2
    assert result.arrow_only_rows == 0
    assert paths.output_mgf.read_text().index("SEQ=FIRST") < paths.output_mgf.read_text().index("SEQ=SECOND")


def test_build_writes_missing_metadata_and_validates_exact_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source_mgf_dir = tmp_path / "mgf"
    source_mgf_dir.mkdir()
    source_mgf = source_mgf_dir / "Test_species.mgf"
    source_mgf.write_text(_mgf_block(0, "OLDMATCH", 500.0, [(100.0, 10.0)]))
    source_arrow_root = tmp_path / "arrow"
    _write_arrow(
        source_arrow_root / "Test_species" / "data-00000-of-00001.arrow",
        [
            _row(2, "MISSING", 600.0, [(110.0, 11.0)]),
            _row(1, "MATCHED", 500.0, [(100.0, 10.0)]),
        ],
    )
    (source_arrow_root / "dataset_info.json").write_text(
        json.dumps({"splits": {"Test_species": {"num_examples": 2, "num_bytes": 0}}})
    )
    monkeypatch.setattr(builder, "_EXPECTED_SPECIES", ("Test_species",))
    monkeypatch.setattr(builder, "_EXPECTED_SPECIES_COUNTS", {"Test_species": (2, 1, 1)})
    monkeypatch.setattr(builder, "_EXPECTED_TOTAL_SPECTRA", 2)
    monkeypatch.setattr(builder, "_EXPECTED_TOTAL_MATCHED", 1)
    monkeypatch.setattr(builder, "_EXPECTED_TOTAL_MISSING", 1)
    output_root = tmp_path / "output"

    builder.build(source_arrow_root, source_mgf_dir, output_root)

    metadata = json.loads((output_root / "metadata.json").read_text())
    species_metadata = metadata["species"][0]
    assert metadata["total_retained_rows"] == 2
    assert metadata["total_matched_rows"] == 1
    assert metadata["total_missing_rows"] == 1
    assert metadata["total_matched_rows"] + metadata["total_missing_rows"] == metadata["total_retained_rows"]
    assert species_metadata["matched_rows"] == 1
    assert species_metadata["missing_rows"] == 1
    assert species_metadata["missing_mgf"] == str(output_root / "missing_mgf" / "Test_species.mgf")
    assert species_metadata["missing_manifest_path"] == str(output_root / "missing_manifests" / "Test_species.csv")
    assert (output_root / "missing_mgf" / "Test_species.mgf").read_text().count("BEGIN IONS") == 1
    assert builder.hdf_rows(output_root / "hdf" / "Test_species.hdf") == 2
    assert species_metadata["output_hdf"] == str(output_root / "hdf" / "Test_species.hdf")
    assert len(pd.read_csv(output_root / "missing_manifests" / "Test_species.csv")) == 1


def test_build_rejects_wrong_missing_cardinality_and_cleans_fresh_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source_mgf_dir = tmp_path / "mgf"
    source_mgf_dir.mkdir()
    (source_mgf_dir / "Test_species.mgf").write_text(_mgf_block(0, "MATCHED", 500.0, [(100.0, 10.0)]))
    source_arrow_root = tmp_path / "arrow"
    _write_arrow(
        source_arrow_root / "Test_species" / "data-00000-of-00001.arrow",
        [_row(1, "MATCHED", 500.0, [(100.0, 10.0)])],
    )
    monkeypatch.setattr(builder, "_EXPECTED_SPECIES", ("Test_species",))
    monkeypatch.setattr(builder, "_EXPECTED_SPECIES_COUNTS", {"Test_species": (1, 0, 1)})
    monkeypatch.setattr(builder, "_EXPECTED_TOTAL_SPECTRA", 1)
    monkeypatch.setattr(builder, "_EXPECTED_TOTAL_MATCHED", 0)
    monkeypatch.setattr(builder, "_EXPECTED_TOTAL_MISSING", 1)
    output_root = tmp_path / "fresh-output"

    with pytest.raises(ValueError, match=r"cardinalities \(full, matched, missing\)"):
        builder.build(source_arrow_root, source_mgf_dir, output_root)

    assert not output_root.exists()


def test_fresh_build_cleanup_preserves_original_matching_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source_mgf_dir = tmp_path / "mgf"
    source_mgf_dir.mkdir()
    block = _mgf_block(0, "PEPTIDE", 500.0, [(100.0, 10.0)])
    (source_mgf_dir / "Test_species.mgf").write_text(block + block.replace("Index=0", "Index=1"))
    source_arrow_root = tmp_path / "arrow"
    _write_arrow(
        source_arrow_root / "Test_species" / "data-00000-of-00001.arrow",
        [_row(1, "PEPTIDE", 500.0, [(100.0, 10.0)])],
    )
    output_root = tmp_path / "fresh-output"
    monkeypatch.setattr(builder, "_EXPECTED_SPECIES", ("Test_species",))
    monkeypatch.setattr(builder, "_EXPECTED_TOTAL_SPECTRA", 1)

    with pytest.raises(ValueError, match="target spectrum matched more than once"):
        builder.build(source_arrow_root, source_mgf_dir, output_root)

    assert not output_root.exists()


def test_build_never_removes_preexisting_output_root(tmp_path: Path):
    source_arrow_root = tmp_path / "arrow"
    source_mgf_dir = tmp_path / "mgf"
    output_root = tmp_path / "existing"
    output_root.mkdir()
    marker = output_root / "keep.txt"
    marker.write_text("keep")

    with pytest.raises(FileExistsError, match="refusing to overwrite output root"):
        builder.build(source_arrow_root, source_mgf_dir, output_root)

    assert marker.read_text() == "keep"
