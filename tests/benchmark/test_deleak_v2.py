import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from experiments.benchmark import deleak_v2
from experiments.benchmark.deleak_v2 import (
    MANIFEST_COLUMNS,
    _load_exclusion_union,
    _parse_mgf_block,
    app,
    bare_sequence,
    build_keep_manifest,
    extract_massivekb_sequences,
    load_exclusion_union,
    materialize_curated_cell,
)

runner = CliRunner()


def _canonical_exclusions(monkeypatch, tmp_path, *, capped20="PEPTIDE\n", massive=""):
    exclusion_dir = tmp_path / "canonical_exclusions"
    exclusion_dir.mkdir(exist_ok=True)
    capped20_path = exclusion_dir / "training_sequences_capped20.txt"
    massive_path = exclusion_dir / "training_sequences_massive.txt"
    capped20_path.write_text(capped20)
    massive_path.write_text(massive)
    monkeypatch.setattr(deleak_v2, "CAPPED20_EXCLUSION_FILE", capped20_path)
    monkeypatch.setattr(deleak_v2, "MASSIVEKB_EXCLUSION_FILE", massive_path)
    monkeypatch.setattr(
        deleak_v2,
        "CAPPED20_SHA256",
        hashlib.sha256(capped20_path.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(
        deleak_v2,
        "MASSIVEKB_SHA256",
        hashlib.sha256(massive_path.read_bytes()).hexdigest(),
        raising=False,
    )
    return [capped20_path, massive_path]


def _write_source_mgf(path, *, include_last_scan=True):
    last_scan = "SCANS=103\n" if include_last_scan else ""
    path.write_text(
        f"""BEGIN IONS
TITLE=Index=17,SourceFile=species.raw
SCANS=101
SEQ=PEPTIDE
PEPMASS=500.25
CHARGE=2+
RTINSECONDS=12.5
100.0 10.0
END IONS
BEGIN IONS
TITLE=Index=18,SourceFile=species.raw
SCANS=102
SEQ=INVALID
PEPMASS=600.25
CHARGE=2+
RTINSECONDS=14.0
END IONS
BEGIN IONS
TITLE=Index=19,SourceFile=species.raw
{last_scan}SEQ=PEPTLDE
PEPMASS=700.25
CHARGE=3+
RTINSECONDS=16.5
200.0 20.0
END IONS
"""
    )


def _write_source_hdf(path, *, second_mz=700.25, spec_idx=None):
    with h5py.File(path, "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=np.asarray([b"PEPTIDE", b"PEPTLDE"]))
        precursor.create_dataset("charge", data=np.asarray([2, 3]))
        precursor.create_dataset("precursor_mz", data=np.asarray([500.25, second_mz]))
        precursor.create_dataset("rt", data=np.asarray([12.5, 16.5]))
        if spec_idx is not None:
            precursor.create_dataset("spec_idx", data=np.asarray(spec_idx))


def _write_training_shard(path, sequences):
    with h5py.File(path, "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=np.asarray(sequences, dtype="S"))


def test_extract_massivekb_sequences_writes_sorted_unique_cache_and_provenance(tmp_path):
    source_dir = tmp_path / "training"
    source_dir.mkdir()
    _write_training_shard(source_dir / "b.hdf", ["PEPTIDE", "ALPHA"])
    _write_training_shard(source_dir / "a.hdf", ["BETA", "PEPTIDE"])
    output_path = tmp_path / "exclusions" / "training_sequences_massive.txt"

    metadata = extract_massivekb_sequences(source_dir, output_path)

    assert output_path.read_text() == "ALPHA\nBETA\nPEPTIDE\n"
    assert metadata["source_hdf_count"] == 2
    assert metadata["source_precursor_rows"] == 4
    assert metadata["unique_sequences"] == 3
    assert metadata["output_sha256"] == hashlib.sha256(output_path.read_bytes()).hexdigest()
    assert metadata["source_dir"] == str(source_dir.absolute())
    assert metadata["source_inventory_sha256"]
    assert json.loads(output_path.with_suffix(".txt.metadata.json").read_text()) == metadata
    marker = json.loads(output_path.with_suffix(".txt.complete.json").read_text())
    assert marker["output_sha256"] == metadata["output_sha256"]
    assert (
        marker["metadata_sha256"]
        == hashlib.sha256(output_path.with_suffix(".txt.metadata.json").read_bytes()).hexdigest()
    )


def test_extract_massivekb_sequences_rejects_valid_complete_generation(tmp_path):
    source_dir = tmp_path / "training"
    source_dir.mkdir()
    _write_training_shard(source_dir / "part.hdf", ["PEPTIDE"])
    output_path = tmp_path / "training_sequences_massive.txt"
    extract_massivekb_sequences(source_dir, output_path)
    generation_paths = [
        output_path,
        output_path.with_suffix(".txt.metadata.json"),
        output_path.with_suffix(".txt.complete.json"),
    ]
    before = {path: path.read_bytes() for path in generation_paths}

    with pytest.raises(FileExistsError, match="complete output generation already exists"):
        extract_massivekb_sequences(source_dir, output_path)

    assert {path: path.read_bytes() for path in generation_paths} == before
    assert not list(tmp_path.glob(".training_sequences_massive.txt.torn-*"))


@pytest.mark.parametrize(
    ("interrupted_member", "quarantined_names"),
    [
        ("output", {"training_sequences_massive.txt"}),
        (
            "metadata",
            {"training_sequences_massive.txt", "training_sequences_massive.txt.metadata.json"},
        ),
    ],
)
def test_extract_massivekb_sequences_recovers_after_interrupted_member_publication(
    tmp_path,
    monkeypatch,
    interrupted_member,
    quarantined_names,
):
    source_dir = tmp_path / "training"
    source_dir.mkdir()
    source_path = source_dir / "part.hdf"
    _write_training_shard(source_path, ["FIRST"])
    output_path = tmp_path / "training_sequences_massive.txt"
    metadata_path = output_path.with_suffix(".txt.metadata.json")
    marker_path = output_path.with_suffix(".txt.complete.json")
    interrupt_after = output_path if interrupted_member == "output" else metadata_path
    real_replace = os.replace

    def interrupt_publication(source, destination):
        real_replace(source, destination)
        if Path(destination) == interrupt_after:
            raise RuntimeError(f"interrupted after {interrupted_member} publication")

    monkeypatch.setattr(deleak_v2.os, "replace", interrupt_publication)
    with pytest.raises(RuntimeError, match=f"interrupted after {interrupted_member}"):
        extract_massivekb_sequences(source_dir, output_path)

    assert output_path.is_file()
    assert output_path.read_text() == "FIRST\n"
    assert metadata_path.is_file() is (interrupted_member == "metadata")
    assert not marker_path.exists()

    _write_training_shard(source_path, ["SECOND"])
    monkeypatch.setattr(deleak_v2.os, "replace", real_replace)
    metadata = extract_massivekb_sequences(source_dir, output_path)

    assert output_path.read_text() == "SECOND\n"
    assert json.loads(metadata_path.read_text()) == metadata
    marker = json.loads(marker_path.read_text())
    assert marker["output_sha256"] == hashlib.sha256(output_path.read_bytes()).hexdigest()
    assert marker["metadata_sha256"] == hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    quarantine_dirs = list(tmp_path.glob(".training_sequences_massive.txt.torn-*"))
    assert len(quarantine_dirs) == 1
    assert {path.name for path in quarantine_dirs[0].iterdir()} == quarantined_names
    assert (quarantine_dirs[0] / output_path.name).read_text() == "FIRST\n"


def test_bare_sequence_removes_modifications_but_preserves_il():
    assert bare_sequence("+42.011PEP[+79.966]TIDE") == "PEPTIDE"
    assert bare_sequence("PEPTLDE") != bare_sequence("PEPTIDE")


def test_bare_sequence_rejects_unsupported_syntax():
    with pytest.raises(ValueError, match="unsupported peptide syntax"):
        bare_sequence("PEP/TIDE")


def test_parse_mgf_block_can_match_hdf_that_kept_legacy_pyroglu():
    block = """BEGIN IONS
TITLE=Index=27,SourceFile=species.raw
SEQ=-145.085QTSEFLPSLF
PEPMASS=576.284597
CHARGE=2+
RTINSECONDS=38.868
100.0 10.0
END IONS
""".splitlines(keepends=True)

    assert not _parse_mgf_block(block, 27)["accepted"]
    parsed = _parse_mgf_block(block, 27, accept_malformed_pyroglu=True)
    assert parsed["accepted"]
    assert parsed["parsed_sequence"] == "QTSEFLPSLF"


def test_materialized_hdf_keeps_opted_in_pyroglu_and_dense_scan(tmp_path, monkeypatch):
    source_mgf_dir = tmp_path / "source_mgf"
    source_hdf_dir = tmp_path / "source_hdf"
    source_mgf_dir.mkdir()
    source_hdf_dir.mkdir()
    (source_mgf_dir / "species.mgf").write_text(
        """BEGIN IONS
TITLE=Index=27,SourceFile=species.raw
SEQ=-145.085QTSEFLPSLF
PEPMASS=576.284597
CHARGE=2+
RTINSECONDS=38.868
100.0 10.0
END IONS
"""
    )
    with h5py.File(source_hdf_dir / "species.hdf", "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=np.asarray([b"QTSEFLPSLF"]))
        precursor.create_dataset("charge", data=np.asarray([2]))
        precursor.create_dataset("precursor_mz", data=np.asarray([576.284597]))
        precursor.create_dataset("rt", data=np.asarray([38.868]))
    exclusions = _canonical_exclusions(monkeypatch, tmp_path, capped20="")
    manifest, _ = build_keep_manifest(
        source_mgf_dir,
        source_hdf_dir,
        exclusions,
        accept_malformed_pyroglu=True,
    )
    out_mgf_dir = tmp_path / "curated" / "maximal_deleaked" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "maximal_deleaked" / "hdf"

    materialize_curated_cell(
        manifest,
        source_mgf_dir,
        out_mgf_dir,
        out_hdf_dir,
        exclusion_files=exclusions,
        accept_malformed_pyroglu=True,
    )

    with h5py.File(out_hdf_dir / "species.hdf", "r") as handle:
        precursor = handle["library/precursor_df"]
        assert len(precursor["sequence"]) == 1
        assert precursor["spec_idx"][:].tolist() == [0]


def test_load_exclusion_union_requires_every_source(tmp_path):
    readable = tmp_path / "meta.txt"
    readable.write_text("PEPTIDE\n")
    missing = tmp_path / "MassiveKB.txt"

    with pytest.raises(PermissionError, match="MassiveKB"):
        _load_exclusion_union(
            [readable, missing],
            expected_sources=(readable, missing),
            expected_hashes={readable: hashlib.sha256(readable.read_bytes()).hexdigest()},
        )


def test_load_exclusion_union_requires_exactly_two_canonical_sources(tmp_path):
    capped20 = tmp_path / "training_sequences_capped20.txt"
    massive = tmp_path / "training_sequences_massive.txt"
    arbitrary = tmp_path / "arbitrary.txt"
    for path in (capped20, massive, arbitrary):
        path.write_text("PEPTIDE\n")

    with pytest.raises(ValueError, match="exactly the canonical sources"):
        _load_exclusion_union(
            [arbitrary],
            expected_sources=(capped20, massive),
            expected_hashes={},
        )


def test_load_exclusion_union_validates_capped20_hash(tmp_path):
    capped20 = tmp_path / "training_sequences_capped20.txt"
    massive = tmp_path / "training_sequences_massive.txt"
    capped20.write_text("WRONG\n")
    massive.write_text("PEPTIDE\n")

    with pytest.raises(ValueError, match="capped20.*SHA-256"):
        _load_exclusion_union(
            [capped20, massive],
            expected_sources=(capped20, massive),
            expected_hashes={capped20: "0" * 64},
        )


def test_load_exclusion_union_validates_massivekb_hash(tmp_path, monkeypatch):
    exclusions = _canonical_exclusions(monkeypatch, tmp_path, massive="PEPTIDE\n")
    exclusions[1].write_text("CHANGED\n")

    with pytest.raises(ValueError, match="training_sequences_massive.*SHA-256"):
        load_exclusion_union(exclusions)


def test_load_exclusion_union_rejects_prohibited_massive_wout_substitute(tmp_path):
    capped20 = tmp_path / "training_sequences_capped20.txt"
    prohibited = tmp_path / "massive" / "wout" / "training_sequences_massive_wout.txt"
    prohibited.parent.mkdir(parents=True)
    capped20.write_text("PEPTIDE\n")
    prohibited.write_text("PEPTLDE\n")

    with pytest.raises(ValueError, match="prohibited MassiveKB substitute"):
        _load_exclusion_union(
            [capped20, prohibited],
            expected_sources=(capped20, tmp_path / "training_sequences_massive.txt"),
            expected_hashes={},
        )


def test_build_keep_manifest_replays_parser_acceptance_and_records_provenance(tmp_path, monkeypatch):
    mgf_dir = tmp_path / "mgf"
    hdf_dir = tmp_path / "hdf"
    mgf_dir.mkdir()
    hdf_dir.mkdir()
    source_mgf = mgf_dir / "species.mgf"
    source_hdf = hdf_dir / "species.hdf"
    _write_source_mgf(source_mgf)
    _write_source_hdf(source_hdf)
    exclusions = _canonical_exclusions(monkeypatch, tmp_path)

    manifest, metadata = build_keep_manifest(mgf_dir, hdf_dir, exclusions)

    assert list(manifest.columns) == MANIFEST_COLUMNS
    assert manifest["mgf_row"].tolist() == [0, 1, 2]
    assert manifest["hdf_row"].tolist()[0] == 0
    assert pd.isna(manifest["hdf_row"].tolist()[1])
    assert manifest["hdf_row"].tolist()[2] == 1
    assert manifest["retained"].tolist() == [False, False, True]
    assert metadata["total"] == 3
    assert metadata["accepted"] == 2
    assert metadata["retained"] == 1
    assert metadata["sources"]["species"]["mgf_sha256"] == hashlib.sha256(source_mgf.read_bytes()).hexdigest()
    assert metadata["sources"]["species"]["hdf_sha256"] == hashlib.sha256(source_hdf.read_bytes()).hexdigest()
    assert metadata["exclusion_hashes"] == {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in exclusions
    }


def test_build_keep_manifest_replaces_zero_placeholder_spec_idx_with_row_ordinals(tmp_path, monkeypatch):
    mgf_dir = tmp_path / "mgf"
    hdf_dir = tmp_path / "hdf"
    mgf_dir.mkdir()
    hdf_dir.mkdir()
    _write_source_mgf(mgf_dir / "species.mgf")
    _write_source_hdf(hdf_dir / "species.hdf", spec_idx=[0, 0])
    exclusions = _canonical_exclusions(monkeypatch, tmp_path)

    manifest, metadata = build_keep_manifest(mgf_dir, hdf_dir, exclusions)

    assert manifest["hdf_spec_idx"].dropna().astype(int).tolist() == [0, 1]
    assert metadata["sources"]["species"]["hdf_spec_idx_mode"] == "row_ordinal_zero_placeholder"


def test_build_keep_manifest_raises_on_first_hdf_mismatch(tmp_path, monkeypatch):
    mgf_dir = tmp_path / "mgf"
    hdf_dir = tmp_path / "hdf"
    mgf_dir.mkdir()
    hdf_dir.mkdir()
    _write_source_mgf(mgf_dir / "species.mgf")
    _write_source_hdf(hdf_dir / "species.hdf", second_mz=700.5)
    exclusions = _canonical_exclusions(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match=r"species.*source row 2"):
        build_keep_manifest(mgf_dir, hdf_dir, exclusions)


def test_build_keep_manifest_rejects_non_finite_precursor_comparison(tmp_path, monkeypatch):
    mgf_dir = tmp_path / "mgf"
    hdf_dir = tmp_path / "hdf"
    mgf_dir.mkdir()
    hdf_dir.mkdir()
    _write_source_mgf(mgf_dir / "species.mgf")
    _write_source_hdf(hdf_dir / "species.hdf", second_mz=float("nan"))
    exclusions = _canonical_exclusions(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match=r"species.*source row 2"):
        build_keep_manifest(mgf_dir, hdf_dir, exclusions)


def test_manifest_has_zero_retained_overlap(tmp_path, monkeypatch):
    mgf_dir = tmp_path / "mgf"
    hdf_dir = tmp_path / "hdf"
    mgf_dir.mkdir()
    hdf_dir.mkdir()
    _write_source_mgf(mgf_dir / "species.mgf")
    _write_source_hdf(hdf_dir / "species.hdf")
    exclusion_files = _canonical_exclusions(monkeypatch, tmp_path)
    exclusions = load_exclusion_union(exclusion_files)

    manifest, _ = build_keep_manifest(mgf_dir, hdf_dir, exclusion_files)

    retained = set(manifest.loc[manifest.retained, "bare_sequence"])
    assert retained.isdisjoint(exclusions)


def test_curated_cell_rejects_species_with_no_retained_spectra_before_writing(tmp_path, monkeypatch):
    source_mgf_dir = tmp_path / "source_mgf"
    source_hdf_dir = tmp_path / "source_hdf"
    source_mgf_dir.mkdir()
    source_hdf_dir.mkdir()
    _write_source_mgf(source_mgf_dir / "species.mgf")
    _write_source_hdf(source_hdf_dir / "species.hdf")
    exclusions = _canonical_exclusions(monkeypatch, tmp_path, capped20="PEPTIDE\nPEPTLDE\n")
    manifest, _ = build_keep_manifest(source_mgf_dir, source_hdf_dir, exclusions)
    out_mgf_dir = tmp_path / "curated" / "maximal" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "maximal" / "hdf"

    with pytest.raises(ValueError, match="no retained spectra for: species"):
        materialize_curated_cell(manifest, source_mgf_dir, out_mgf_dir, out_hdf_dir, exclusion_files=exclusions)

    assert not out_mgf_dir.exists()
    assert not out_hdf_dir.exists()


def test_curated_mgf_reassigns_dense_scans_and_preserves_blocks(tmp_path, monkeypatch):
    source_mgf_dir = tmp_path / "source_mgf"
    source_hdf_dir = tmp_path / "source_hdf"
    source_mgf_dir.mkdir()
    source_hdf_dir.mkdir()
    _write_source_mgf(source_mgf_dir / "species.mgf")
    _write_source_hdf(source_hdf_dir / "species.hdf")
    exclusions = _canonical_exclusions(monkeypatch, tmp_path, capped20="")
    manifest, _ = build_keep_manifest(source_mgf_dir, source_hdf_dir, exclusions)
    out_mgf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "hdf"

    summary = materialize_curated_cell(manifest, source_mgf_dir, out_mgf_dir, out_hdf_dir, exclusion_files=exclusions)

    output_mgf = out_mgf_dir / "species.mgf"
    output_text = output_mgf.read_text()
    assert summary["retained"] == 2
    assert [int(line.removeprefix("SCANS=")) for line in output_text.splitlines() if line.startswith("SCANS=")] == [
        0,
        1,
    ]
    assert "SCANS=101" not in output_text
    assert "TITLE=Index=17,SourceFile=species.raw" in output_text
    assert "TITLE=Index=19,SourceFile=species.raw" in output_text
    assert "100.0 10.0" in output_text
    assert "200.0 20.0" in output_text
    assert "SEQ=INVALID" not in output_text
    assert (out_hdf_dir / "species.hdf").is_file()

    metadata_path = tmp_path / "manifests" / "nine_v2_deleaked" / "metadata.json"
    combined_manifest_path = tmp_path / "manifests" / "nine_v2_deleaked" / "manifest.csv"
    metadata = json.loads(metadata_path.read_text())
    combined_manifest = pd.read_csv(combined_manifest_path)
    assert combined_manifest["mgf_row"].tolist() == manifest["mgf_row"].tolist()
    assert combined_manifest["species"].tolist() == manifest["species"].tolist()
    assert metadata["schema_version"] == 1
    assert metadata["total"] == 3
    assert metadata["accepted"] == 2
    assert metadata["retained"] == 2
    assert metadata["outputs"]["species"]["mgf_sha256"] == hashlib.sha256(output_mgf.read_bytes()).hexdigest()
    assert (
        metadata["outputs"]["species"]["hdf_sha256"]
        == hashlib.sha256((out_hdf_dir / "species.hdf").read_bytes()).hexdigest()
    )


def test_curated_cell_rejects_retained_parser_exclusion_before_writing(tmp_path, monkeypatch):
    source_mgf_dir = tmp_path / "source_mgf"
    source_hdf_dir = tmp_path / "source_hdf"
    source_mgf_dir.mkdir()
    source_hdf_dir.mkdir()
    _write_source_mgf(source_mgf_dir / "species.mgf")
    _write_source_hdf(source_hdf_dir / "species.hdf")
    exclusions = _canonical_exclusions(monkeypatch, tmp_path)
    manifest, _ = build_keep_manifest(source_mgf_dir, source_hdf_dir, exclusions)
    manifest.loc[manifest["mgf_row"] == 1, "retained"] = True
    out_mgf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "hdf"

    with pytest.raises(ValueError, match="rejected parser row"):
        materialize_curated_cell(manifest, source_mgf_dir, out_mgf_dir, out_hdf_dir, exclusion_files=exclusions)

    assert not out_mgf_dir.exists()
    assert not out_hdf_dir.exists()


@pytest.mark.parametrize("missing_key", [None, "exclusion_hashes", "sources"])
def test_curated_cell_requires_complete_manifest_provenance(tmp_path, monkeypatch, missing_key):
    source_mgf_dir = tmp_path / "source_mgf"
    source_hdf_dir = tmp_path / "source_hdf"
    source_mgf_dir.mkdir()
    source_hdf_dir.mkdir()
    _write_source_mgf(source_mgf_dir / "species.mgf")
    _write_source_hdf(source_hdf_dir / "species.hdf")
    exclusions = _canonical_exclusions(monkeypatch, tmp_path, capped20="")
    manifest, _ = build_keep_manifest(source_mgf_dir, source_hdf_dir, exclusions)
    if missing_key is None:
        manifest.attrs.clear()
    else:
        del manifest.attrs["metadata"][missing_key]
    out_mgf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "hdf"

    with pytest.raises(ValueError, match="manifest provenance"):
        materialize_curated_cell(manifest, source_mgf_dir, out_mgf_dir, out_hdf_dir, exclusion_files=exclusions)

    assert not out_mgf_dir.exists()
    assert not out_hdf_dir.exists()


def test_curated_cell_rejects_changed_source_mgf_before_writing(tmp_path, monkeypatch):
    source_mgf_dir = tmp_path / "source_mgf"
    source_hdf_dir = tmp_path / "source_hdf"
    source_mgf_dir.mkdir()
    source_hdf_dir.mkdir()
    source_mgf = source_mgf_dir / "species.mgf"
    _write_source_mgf(source_mgf)
    _write_source_hdf(source_hdf_dir / "species.hdf")
    exclusions = _canonical_exclusions(monkeypatch, tmp_path, capped20="")
    manifest, _ = build_keep_manifest(source_mgf_dir, source_hdf_dir, exclusions)
    source_mgf.write_text(source_mgf.read_text() + "# changed\n")
    out_mgf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "hdf"

    with pytest.raises(ValueError, match="source MGF SHA-256 mismatch"):
        materialize_curated_cell(manifest, source_mgf_dir, out_mgf_dir, out_hdf_dir, exclusion_files=exclusions)

    assert not out_mgf_dir.exists()
    assert not out_hdf_dir.exists()


@pytest.mark.parametrize(
    ("mgf_target", "hdf_target"),
    [
        ("mgf_equal", "safe"),
        ("hdf_nested", "safe"),
        ("safe", "hdf_equal"),
        ("safe", "mgf_nested"),
    ],
)
def test_curated_cell_rejects_outputs_within_any_source_directory(
    tmp_path,
    monkeypatch,
    mgf_target,
    hdf_target,
):
    source_mgf_dir = tmp_path / "source_mgf"
    source_hdf_dir = tmp_path / "source_hdf"
    source_mgf_dir.mkdir()
    source_hdf_dir.mkdir()
    source_mgf = source_mgf_dir / "species.mgf"
    source_hdf = source_hdf_dir / "species.hdf"
    _write_source_mgf(source_mgf)
    _write_source_hdf(source_hdf)
    exclusions = _canonical_exclusions(monkeypatch, tmp_path, capped20="")
    manifest, _ = build_keep_manifest(source_mgf_dir, source_hdf_dir, exclusions)
    before_mgf = source_mgf.read_bytes()
    before_hdf = source_hdf.read_bytes()
    targets = {
        "safe": tmp_path / "safe_output",
        "mgf_equal": source_mgf_dir,
        "mgf_nested": source_mgf_dir / "nested",
        "hdf_equal": source_hdf_dir,
        "hdf_nested": source_hdf_dir / "nested",
    }

    with pytest.raises(ValueError, match="output directory overlaps source"):
        materialize_curated_cell(
            manifest,
            source_mgf_dir,
            targets[mgf_target],
            targets[hdf_target],
            exclusion_files=exclusions,
        )

    assert source_mgf.read_bytes() == before_mgf
    assert source_hdf.read_bytes() == before_hdf


@pytest.mark.parametrize(
    ("artifact", "link_kind"),
    [
        ("mgf", "symlink"),
        ("mgf", "hardlink"),
        ("hdf", "symlink"),
        ("hdf", "hardlink"),
    ],
)
def test_curated_cell_rejects_destination_artifact_aliases_before_writing(
    tmp_path,
    monkeypatch,
    artifact,
    link_kind,
):
    source_mgf_dir = tmp_path / "source_mgf"
    source_hdf_dir = tmp_path / "source_hdf"
    source_mgf_dir.mkdir()
    source_hdf_dir.mkdir()
    source_mgf = source_mgf_dir / "species.mgf"
    source_hdf = source_hdf_dir / "species.hdf"
    _write_source_mgf(source_mgf)
    _write_source_hdf(source_hdf)
    exclusions = _canonical_exclusions(monkeypatch, tmp_path, capped20="")
    manifest, _ = build_keep_manifest(source_mgf_dir, source_hdf_dir, exclusions)
    out_mgf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "hdf"
    out_mgf_dir.mkdir(parents=True)
    out_hdf_dir.mkdir(parents=True)
    sources = {"mgf": source_mgf, "hdf": source_hdf}
    output_dirs = {"mgf": out_mgf_dir, "hdf": out_hdf_dir}
    destination = output_dirs[artifact] / f"species.{artifact}"
    if link_kind == "symlink":
        destination.symlink_to(sources[artifact])
    else:
        os.link(sources[artifact], destination)
    before_mgf = source_mgf.read_bytes()
    before_hdf = source_hdf.read_bytes()

    with pytest.raises(ValueError, match="destination artifact aliases source"):
        materialize_curated_cell(manifest, source_mgf_dir, out_mgf_dir, out_hdf_dir, exclusion_files=exclusions)

    assert source_mgf.read_bytes() == before_mgf
    assert source_hdf.read_bytes() == before_hdf
    assert list(out_mgf_dir.iterdir()) + list(out_hdf_dir.iterdir()) == [destination]
    assert not (tmp_path / "manifests" / "nine_v2_deleaked").exists()


def test_curated_cell_inserts_dense_scan_when_source_block_has_none(tmp_path, monkeypatch):
    source_mgf_dir = tmp_path / "source_mgf"
    source_hdf_dir = tmp_path / "source_hdf"
    source_mgf_dir.mkdir()
    source_hdf_dir.mkdir()
    _write_source_mgf(source_mgf_dir / "species.mgf", include_last_scan=False)
    _write_source_hdf(source_hdf_dir / "species.hdf")
    exclusions = _canonical_exclusions(monkeypatch, tmp_path, capped20="PEPTIDE\n")
    manifest, _ = build_keep_manifest(source_mgf_dir, source_hdf_dir, exclusions)
    out_mgf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "hdf"

    materialize_curated_cell(manifest, source_mgf_dir, out_mgf_dir, out_hdf_dir, exclusion_files=exclusions)

    output = (out_mgf_dir / "species.mgf").read_text()
    assert output.count("SCANS=") == 1
    assert "SCANS=0" in output


def test_build_cli_writes_manifest_and_curated_cell(tmp_path, monkeypatch):
    source_mgf_dir = tmp_path / "source_mgf"
    source_hdf_dir = tmp_path / "source_hdf"
    source_mgf_dir.mkdir()
    source_hdf_dir.mkdir()
    _write_source_mgf(source_mgf_dir / "species.mgf")
    _write_source_hdf(source_hdf_dir / "species.hdf")
    _canonical_exclusions(monkeypatch, tmp_path)
    out_mgf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "hdf"

    result = runner.invoke(
        app,
        [
            "build",
            str(source_mgf_dir),
            str(source_hdf_dir),
            "--out-mgf-dir",
            str(out_mgf_dir),
            "--out-hdf-dir",
            str(out_hdf_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "manifests" / "nine_v2_deleaked" / "species.csv").is_file()
    assert (out_mgf_dir / "species.mgf").is_file()
    assert (out_hdf_dir / "species.hdf").is_file()


def test_build_cli_hard_codes_canonical_exclusion_sources():
    result = runner.invoke(app, ["build", "--help"])

    assert result.exit_code == 0, result.output
    assert "--exclusion-file" not in result.output


def _maximal_exclusions(monkeypatch, tmp_path, names=("proteometools", "compomics_pride", "modanovo")):
    """Pin the canonical pair plus one manifest cache per name, returning every source path."""
    canonical = _canonical_exclusions(monkeypatch, tmp_path, capped20="")
    maximal_dir = tmp_path / "maximal"
    maximal_dir.mkdir()
    entries = []
    for name in names:
        cache = maximal_dir / f"{name}.txt"
        cache.write_text(f"{name.upper().replace('_', '')}K\n")
        entries.append({"name": name, "output": str(cache), "sha256": hashlib.sha256(cache.read_bytes()).hexdigest()})
    manifest_file = maximal_dir / "manifest.json"
    manifest_file.write_text(json.dumps(entries))
    monkeypatch.setattr(deleak_v2, "MAXIMAL_MANIFEST_FILE", manifest_file)
    return canonical + [maximal_dir / f"{name}.txt" for name in names]


def test_build_maximal_cli_materializes_cell_with_more_than_two_exclusion_sources(tmp_path, monkeypatch):
    source_mgf_dir = tmp_path / "source_mgf"
    source_hdf_dir = tmp_path / "source_hdf"
    source_mgf_dir.mkdir()
    source_hdf_dir.mkdir()
    _write_source_mgf(source_mgf_dir / "species.mgf")
    _write_source_hdf(source_hdf_dir / "species.hdf")
    sources = _maximal_exclusions(monkeypatch, tmp_path)
    out_mgf_dir = tmp_path / "curated" / "nine_v2_maximal_deleaked" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "nine_v2_maximal_deleaked" / "hdf"

    result = runner.invoke(
        app,
        [
            "build-maximal",
            str(source_mgf_dir),
            str(source_hdf_dir),
            "--out-mgf-dir",
            str(out_mgf_dir),
            "--out-hdf-dir",
            str(out_hdf_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert (out_mgf_dir / "species.mgf").is_file()
    assert (out_hdf_dir / "species.hdf").is_file()
    metadata = json.loads((tmp_path / "manifests" / "nine_v2_maximal_deleaked" / "metadata.json").read_text())
    assert len(sources) == 5
    assert {deleak_v2._canonical_path(Path(path)) for path in metadata["exclusion_hashes"]} == {
        deleak_v2._canonical_path(path) for path in sources
    }
    assert metadata["retained"] == 2
    assert metadata["outputs"]["species"]["retained"] == 2


def test_curated_cell_rejects_manifest_built_from_different_exclusion_sources(tmp_path, monkeypatch):
    source_mgf_dir = tmp_path / "source_mgf"
    source_hdf_dir = tmp_path / "source_hdf"
    source_mgf_dir.mkdir()
    source_hdf_dir.mkdir()
    _write_source_mgf(source_mgf_dir / "species.mgf")
    _write_source_hdf(source_hdf_dir / "species.hdf")
    sources = _maximal_exclusions(monkeypatch, tmp_path)
    manifest, _ = build_keep_manifest(
        source_mgf_dir,
        source_hdf_dir,
        sources,
        exclusion_loader=deleak_v2.load_maximal_exclusion_union,
    )
    out_mgf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "hdf"

    with pytest.raises(ValueError, match="exclusion hashes must be exactly"):
        materialize_curated_cell(
            manifest,
            source_mgf_dir,
            out_mgf_dir,
            out_hdf_dir,
            exclusion_files=sources[:-1],
        )

    assert not out_mgf_dir.exists()
    assert not out_hdf_dir.exists()


def test_subset_job_derives_every_registered_publication_cell():
    script = Path("experiments/benchmark/derive_prediction_subsets.sbatch").read_text()

    assert "five_maximal_deleaked" not in script
    assert "nine_v2_deleaked" not in script.replace("nine_v2_maximal_deleaked", "")
    assert "derive nine_v2_balanced nine_v2_maximal_deleaked" in script
    assert '--manifest "$BENCH/manifests/$destination_cell/manifest.csv"' in script
    assert '--audit "$BENCH/manifests/$destination_cell/audits/$MODEL.csv"' in script
