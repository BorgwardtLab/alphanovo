import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from alphanovo.utils.converters.speclib_to_mgf import format_sequence_with_mods
from experiments.benchmark import deleak
from experiments.benchmark.deleak import (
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
    monkeypatch.setattr(deleak, "CAPPED20_EXCLUSION_FILE", capped20_path)
    monkeypatch.setattr(deleak, "MASSIVEKB_EXCLUSION_FILE", massive_path)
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
{last_scan}SEQ=PEPTLDEK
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
        precursor.create_dataset("sequence", data=np.asarray([b"PEPTIDE", b"PEPTLDEK"]))
        precursor.create_dataset("charge", data=np.asarray([2, 3]))
        precursor.create_dataset("charge_observed", data=np.asarray([2, 3]))
        precursor.create_dataset("precursor_mz", data=np.asarray([500.25, second_mz]))
        precursor.create_dataset("precursor_mz_observed", data=np.asarray([500.25, second_mz]))
        precursor.create_dataset("rt", data=np.asarray([12.5, 16.5]))
        precursor.create_dataset("rt_norm", data=np.asarray([0.5, 1.0]))
        precursor.create_dataset("spec_idx", data=np.asarray([0, 1] if spec_idx is None else spec_idx))
        precursor.create_dataset("flat_frag_start_idx", data=np.asarray([0, 1]))
        precursor.create_dataset("flat_frag_stop_idx", data=np.asarray([1, 2]))
        precursor.create_dataset("mods", data=np.asarray([b"", b""]))
        precursor.create_dataset("mod_sites", data=np.asarray([b"", b""]))
        precursor.create_dataset("nAA", data=np.asarray([7, 8]))
        precursor.create_dataset("isolation_window_target_mz", data=np.asarray([500.0, 700.0]))
        precursor.create_dataset("isolation_window_lower_offset", data=np.asarray([0.5, 1.0]))
        precursor.create_dataset("isolation_window_upper_offset", data=np.asarray([0.75, 1.0]))
        fragments = handle.create_group("library/fragment_df")
        fragments.create_dataset("mz", data=np.asarray([100.0, 200.0]))
        fragments.create_dataset("intensity", data=np.asarray([10.0, 20.0]))


def _write_training_shard(path, sequences):
    with h5py.File(path, "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=np.asarray(sequences, dtype="S"))


@pytest.fixture
def benchmark_inputs(tmp_path):
    mgf_dir = tmp_path / "source_mgf"
    hdf_dir = tmp_path / "source_hdf"
    mgf_dir.mkdir()
    hdf_dir.mkdir()
    _write_source_mgf(mgf_dir / "species.mgf")
    _write_source_hdf(hdf_dir / "species.hdf")
    return mgf_dir, hdf_dir


def test_extract_massivekb_sequences_writes_sorted_unique_cache_and_provenance(tmp_path):
    source_dir = tmp_path / "training"
    source_dir.mkdir()
    _write_training_shard(source_dir / "b.hdf", ["PEPTIDE", "ALPHA"])
    _write_training_shard(source_dir / "a.hdf", ["BETA", "PEPTIDE"])
    output_path = tmp_path / "exclusions" / "training_sequences_massive.txt"

    metadata = extract_massivekb_sequences(source_dir, output_path)

    assert output_path.read_text() == "ALPHA\nBETA\nPEPTLDE\n"
    assert metadata["source_hdf_count"] == 2
    assert metadata["source_precursor_rows"] == 4
    assert metadata["unique_sequences"] == 3
    assert metadata["source_dir"] == str(source_dir.absolute())
    assert json.loads(output_path.with_suffix(".txt.metadata.json").read_text()) == metadata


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

    monkeypatch.setattr(deleak.os, "replace", interrupt_publication)
    with pytest.raises(RuntimeError, match=f"interrupted after {interrupted_member}"):
        extract_massivekb_sequences(source_dir, output_path)

    assert output_path.is_file()
    assert output_path.read_text() == "FLRST\n"
    assert metadata_path.is_file() is (interrupted_member == "metadata")
    assert not marker_path.exists()

    _write_training_shard(source_path, ["SECOND"])
    monkeypatch.setattr(deleak.os, "replace", real_replace)
    metadata = extract_massivekb_sequences(source_dir, output_path)

    assert output_path.read_text() == "SECOND\n"
    assert json.loads(metadata_path.read_text()) == metadata
    quarantine_dirs = list(tmp_path.glob(".training_sequences_massive.txt.torn-*"))
    assert len(quarantine_dirs) == 1
    assert {path.name for path in quarantine_dirs[0].iterdir()} == quarantined_names
    assert (quarantine_dirs[0] / output_path.name).read_text() == "FLRST\n"


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("+42.011PEP[+79.966]TIDE", "PEPTLDE"),
        ("PEPTLDE", "PEPTLDE"),
        ("[arbitrary[3.1.0]label]-IPAI", "LPAL"),
        ("IPAI-[arbitrary[3.1.0]label]", "LPAL"),
        ("[MassShift:-17.027000]-DILK", "DLLK"),
        ("[+42.011]-PEPTIDE", "PEPTLDE"),
        ("PEPTIDE-[MassShift:+17.000]", "PEPTLDE"),
        ("[MassShift:-17.027]-DIC[+57.021]-[MassShift:+1.234]", "DLC"),
        ("PEP/TIDE", None),
        ("PEP-TIDE", None),
        ("-PEPTIDE", None),
        ("PEPTIDE-", None),
        ("[MassShift:-17.027]--PEPTIDE", None),
        ("PEP[+57.021]-TIDE", None),
        ("PEPTIDE--[+1.0]", None),
        ("-[MassShift:+1.0]", None),
        ("[MassShift:+1.0]-[MassShift:+2.0]", None),
    ],
)
def test_bare_sequence_normalizes_residues_and_rejects_unsupported_syntax(sequence, expected):
    if expected is None:
        with pytest.raises(ValueError, match="unsupported peptide syntax"):
            bare_sequence(sequence)
    else:
        assert bare_sequence(sequence) == expected


@pytest.mark.parametrize("stereochemistry", ["1R,3S,5R", "1S,3S,5S"])
def test_deleak_identity_accepts_exported_nested_modification_names(stereochemistry):
    annotation = f"Pro->({stereochemistry})-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P"
    label = format_sequence_with_mods("IPAI", annotation, "2")
    block = f"""BEGIN IONS
TITLE=Index=27
SCANS=27
SEQ={label}
PEPMASS=500.25
CHARGE=2+
RTINSECONDS=12.5
100.0 10.0
END IONS
""".splitlines(keepends=True)

    fields = _parse_mgf_block(block, 27)

    assert fields["accepted"]
    assert fields["sequence"] == label
    assert fields["parsed_sequence"] == "IPAI"
    assert fields["bare_sequence"] == "LPAL"
    assert bare_sequence(label) == bare_sequence("L[arbitrary[3.1.0]label]PAL")


@pytest.mark.parametrize("label", ["IP[name[3.1.0]AI", "IP[name[3.1.0]]AI]"])
def test_deleak_identity_rejects_unbalanced_nested_names(label):
    with pytest.raises(ValueError, match="unsupported peptide syntax"):
        bare_sequence(label)


def test_parse_mgf_block_accepts_declared_terminal_mass_shift_without_inventing_chemistry():
    sequence = "[MassShift:-17.027000]-DIC[+57.021]"
    block = f"""BEGIN IONS
TITLE=Index=27
SCANS=27
SEQ={sequence}
PEPMASS=500.25
CHARGE=2+
RTINSECONDS=12.5
100.0 10.0
END IONS
""".splitlines(keepends=True)

    fields = _parse_mgf_block(block, 27)

    assert fields["accepted"]
    assert fields["sequence"] == sequence
    assert fields["parsed_sequence"] == "DIC"
    assert fields["bare_sequence"] == "DLC"


@pytest.mark.parametrize("sequence", ["-145.085QTSEFLPSLF", "-147.053ETSEFLPSLF"])
def test_parse_mgf_block_rejects_impossible_terminal_pyroglu_mass(sequence):
    block = f"""BEGIN IONS
TITLE=Index=27,SourceFile=species.raw
SEQ={sequence}
PEPMASS=576.284597
CHARGE=2+
RTINSECONDS=38.868
100.0 10.0
END IONS
""".splitlines(keepends=True)

    parsed = _parse_mgf_block(block, 27)
    assert not parsed["accepted"]
    assert parsed["sequence"] == sequence


def test_build_keep_manifest_rejects_hdf_retaining_impossible_pyroglu_mass(tmp_path, monkeypatch):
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
    with pytest.raises(ValueError, match="HDF precursor mismatch for species at source row 1"):
        build_keep_manifest(source_mgf_dir, source_hdf_dir, exclusions)

    with h5py.File(source_hdf_dir / "species.hdf", "r") as handle:
        assert handle["library/precursor_df/sequence"][:].tolist() == [b"QTSEFLPSLF"]


@pytest.mark.parametrize(
    ("selection", "error", "message"),
    [
        ("missing", PermissionError, "required exclusion source is unreadable"),
        ("arbitrary", ValueError, "exactly the canonical sources"),
        ("duplicate", ValueError, "exactly the canonical sources"),
        ("prohibited", ValueError, "prohibited MassiveKB substitute"),
    ],
)
def test_load_exclusion_union_requires_complete_canonical_sources(tmp_path, selection, error, message):
    capped = tmp_path / "capped20.txt"
    massive = tmp_path / "training_sequences_massive.txt"
    arbitrary = tmp_path / "arbitrary.txt"
    prohibited = tmp_path / "massive" / "wout" / "training_sequences_massive_wout.txt"
    prohibited.parent.mkdir(parents=True)
    for path in (capped, arbitrary, prohibited):
        path.write_text("PEPTIDE\n")
    selections = {
        "missing": [capped, massive],
        "arbitrary": [arbitrary],
        "duplicate": [capped, capped],
        "prohibited": [capped, prohibited],
    }
    with pytest.raises(error, match=message):
        _load_exclusion_union(selections[selection], expected_sources=(capped, massive))


def test_build_keep_manifest_replays_parser_acceptance_and_records_provenance(tmp_path, monkeypatch, benchmark_inputs):
    mgf_dir, hdf_dir = benchmark_inputs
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
    assert set(manifest.loc[manifest.retained, "bare_sequence"]).isdisjoint(load_exclusion_union(exclusions))


@pytest.mark.parametrize("training_peptide", ["PEPTIDE", "PEPTLDE"])
@pytest.mark.parametrize("candidate_peptide", ["PEPTIDE", "PEPTLDE"])
def test_build_keep_manifest_excludes_il_equivalent_training_peptides(
    tmp_path, monkeypatch, training_peptide, candidate_peptide
):
    mgf_dir = tmp_path / "mgf"
    hdf_dir = tmp_path / "hdf"
    mgf_dir.mkdir()
    hdf_dir.mkdir()
    source_mgf = mgf_dir / "species.mgf"
    _write_source_mgf(source_mgf)
    source_mgf.write_text(source_mgf.read_text().replace("SEQ=PEPTIDE\n", f"SEQ={candidate_peptide}\n"))
    _write_source_hdf(hdf_dir / "species.hdf")
    exclusions = _canonical_exclusions(monkeypatch, tmp_path, capped20=f"{training_peptide}\n")

    manifest, _ = build_keep_manifest(mgf_dir, hdf_dir, exclusions)

    assert load_exclusion_union(exclusions) == {"PEPTLDE"}
    assert manifest["retained"].tolist() == [False, False, True]
    assert manifest.loc[0, "sequence"] == candidate_peptide
    assert manifest.loc[0, "bare_sequence"] == "PEPTLDE"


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


@pytest.mark.parametrize("second_mz", [700.5, float("nan")], ids=["different-precursor", "non-finite-precursor"])
def test_build_keep_manifest_rejects_precursor_mismatch(tmp_path, monkeypatch, second_mz):
    mgf_dir = tmp_path / "mgf"
    hdf_dir = tmp_path / "hdf"
    mgf_dir.mkdir()
    hdf_dir.mkdir()
    _write_source_mgf(mgf_dir / "species.mgf")
    _write_source_hdf(hdf_dir / "species.hdf", second_mz=second_mz)
    exclusions = _canonical_exclusions(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match=r"species.*source row 2"):
        build_keep_manifest(mgf_dir, hdf_dir, exclusions)


def test_curated_cell_rejects_species_with_no_retained_spectra_before_writing(tmp_path, monkeypatch, benchmark_inputs):
    source_mgf_dir, source_hdf_dir = benchmark_inputs
    exclusions = _canonical_exclusions(monkeypatch, tmp_path, capped20="PEPTIDE\nPEPTLDEK\n")
    manifest, _ = build_keep_manifest(source_mgf_dir, source_hdf_dir, exclusions)
    out_mgf_dir = tmp_path / "curated" / "maximal" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "maximal" / "hdf"

    with pytest.raises(ValueError, match="no retained spectra for: species"):
        materialize_curated_cell(manifest, source_mgf_dir, out_mgf_dir, out_hdf_dir, exclusion_files=exclusions)

    assert not out_mgf_dir.exists()
    assert not out_hdf_dir.exists()


def test_curated_mgf_reassigns_dense_scans_and_preserves_blocks(tmp_path, monkeypatch, benchmark_inputs):
    source_mgf_dir, source_hdf_dir = benchmark_inputs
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


def test_curated_cell_rejects_retained_parser_exclusion_before_writing(tmp_path, monkeypatch, benchmark_inputs):
    source_mgf_dir, source_hdf_dir = benchmark_inputs
    exclusions = _canonical_exclusions(monkeypatch, tmp_path)
    manifest, _ = build_keep_manifest(source_mgf_dir, source_hdf_dir, exclusions)
    manifest.loc[manifest["mgf_row"] == 1, "retained"] = True
    out_mgf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "hdf"

    with pytest.raises(ValueError, match="rejected parser row"):
        materialize_curated_cell(manifest, source_mgf_dir, out_mgf_dir, out_hdf_dir, exclusion_files=exclusions)

    assert not out_mgf_dir.exists()
    assert not out_hdf_dir.exists()


@pytest.mark.parametrize("missing_key", [None, "exclusion_paths", "sources"])
def test_curated_cell_requires_complete_manifest_provenance(tmp_path, monkeypatch, missing_key, benchmark_inputs):
    source_mgf_dir, source_hdf_dir = benchmark_inputs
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
    tmp_path, monkeypatch, mgf_target, hdf_target, benchmark_inputs
):
    source_mgf_dir, source_hdf_dir = benchmark_inputs
    source_mgf = source_mgf_dir / "species.mgf"
    source_hdf = source_hdf_dir / "species.hdf"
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
    tmp_path, monkeypatch, artifact, link_kind, benchmark_inputs
):
    source_mgf_dir, source_hdf_dir = benchmark_inputs
    source_mgf = source_mgf_dir / "species.mgf"
    source_hdf = source_hdf_dir / "species.hdf"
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


def test_build_cli_keeps_exclusion_selection_in_dataset_config():
    result = runner.invoke(app, ["build", "--help"])

    assert result.exit_code == 0, result.output
    assert "--exclusion-file" not in result.output


def _strict_sequence_exclusions(monkeypatch, tmp_path, names=("proteometools", "compomics_pride", "modanovo")):
    """Pin the canonical pair plus one manifest cache per name, returning every source path."""
    canonical = _canonical_exclusions(monkeypatch, tmp_path, capped20="")
    training_sources_dir = tmp_path / "strict_sequence_isolation"
    training_sources_dir.mkdir()
    entries = []
    for name in names:
        cache = training_sources_dir / f"{name}.txt"
        cache.write_text(f"{name.upper().replace('_', '')}K\n")
        entries.append({"name": name, "output": str(cache)})
    manifest_file = training_sources_dir / "manifest.json"
    manifest_file.write_text(json.dumps(entries))
    monkeypatch.setattr(deleak, "STRICT_SEQUENCE_MANIFEST_FILE", manifest_file)
    return canonical + [training_sources_dir / f"{name}.txt" for name in names]


@pytest.mark.parametrize(("command", "retained"), [("build", 1), ("build-strict-sequence-isolation", 2)])
@pytest.mark.parametrize("explicit_config", [False, True], ids=["registry-config", "explicit-config"])
def test_build_cli_materializes_configured_exclusion_policy(
    tmp_path, monkeypatch, benchmark_inputs, command, retained, explicit_config
):
    source_mgf_dir, source_hdf_dir = benchmark_inputs
    if command == "build":
        sources = _canonical_exclusions(monkeypatch, tmp_path)
    else:
        sources = _strict_sequence_exclusions(monkeypatch, tmp_path)
    benchmark = "test_benchmark"
    out_mgf_dir = tmp_path / "curated" / benchmark / "mgf"
    out_hdf_dir = tmp_path / "curated" / benchmark / "hdf"
    arguments = [
        command,
        str(source_mgf_dir),
        str(source_hdf_dir),
        "--out-mgf-dir",
        str(out_mgf_dir),
        "--out-hdf-dir",
        str(out_hdf_dir),
    ]
    if explicit_config:
        config_path = tmp_path / "training_exclusions.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "canonical_caches": {"capped20": str(sources[0]), "massivekb": str(sources[1])},
                    "output_dir": str(deleak.STRICT_SEQUENCE_MANIFEST_FILE.parent),
                }
            )
        )
        arguments.extend(["--config", str(config_path)])
    result = runner.invoke(app, arguments)
    assert result.exit_code == 0, result.output
    assert (out_mgf_dir / "species.mgf").is_file()
    assert (out_hdf_dir / "species.hdf").is_file()
    metadata_dir = tmp_path / "manifests" / benchmark
    assert (metadata_dir / "species.csv").is_file()
    metadata = json.loads((metadata_dir / "metadata.json").read_text())
    assert {deleak._canonical_path(Path(path)) for path in metadata["exclusion_paths"]} == {
        deleak._canonical_path(path) for path in sources
    }
    assert metadata["retained"] == retained
    assert metadata["outputs"]["species"]["retained"] == retained


def test_curated_cell_rejects_manifest_built_from_different_exclusion_sources(tmp_path, monkeypatch, benchmark_inputs):
    source_mgf_dir, source_hdf_dir = benchmark_inputs
    sources = _strict_sequence_exclusions(monkeypatch, tmp_path)
    manifest, _ = build_keep_manifest(
        source_mgf_dir,
        source_hdf_dir,
        sources,
        exclusion_loader=deleak.load_strict_sequence_exclusion_union,
    )
    out_mgf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "mgf"
    out_hdf_dir = tmp_path / "curated" / "nine_v2_deleaked" / "hdf"

    with pytest.raises(ValueError, match="exclusion paths must be exactly"):
        materialize_curated_cell(
            manifest,
            source_mgf_dir,
            out_mgf_dir,
            out_hdf_dir,
            exclusion_files=sources[:-1],
        )

    assert not out_mgf_dir.exists()
    assert not out_hdf_dir.exists()


@pytest.fixture
def registered_benchmark(tmp_path, monkeypatch, benchmark_inputs):
    mgf_dir, hdf_dir = benchmark_inputs
    source_mgf = mgf_dir / "species.mgf"
    source_blocks = list(deleak._iter_mgf_blocks(source_mgf))
    source_mgf.write_text("".join(line for block in (source_blocks[0], source_blocks[2]) for line in block))
    canonical = _canonical_exclusions(monkeypatch, tmp_path, capped20="")
    caches = tmp_path / "training_sources"
    caches.mkdir()
    entries = []
    for name, peptide in (("ModelA", "PEPTIDE"), ("ModelB", "PEPTLDEK")):
        output = caches / f"{name}.txt"
        output.write_text(peptide + "\n")
        entries.append({"name": name, "models": [name], "output": str(output)})
    (caches / "manifest.json").write_text(json.dumps(entries))
    exclusion_config = tmp_path / "training_exclusions.yaml"
    exclusion_config.write_text(
        yaml.safe_dump(
            {
                "output_dir": str(caches),
                "canonical_caches": dict(zip(("capped20", "massivekb"), map(str, canonical), strict=True)),
                "sources": {name: {"models": [name]} for name in ("ModelA", "ModelB")},
            }
        )
    )
    datasets = tmp_path / "datasets.yaml"
    datasets.write_text(
        yaml.safe_dump(
            {
                "root": str(tmp_path),
                "training_exclusions": exclusion_config.name,
                "cells": {
                    "nine_species": {
                        "species_set": "nine",
                        "precursor_match_mode": "window",
                        "mgf_dir": str(mgf_dir),
                        "hdf_dir": str(hdf_dir),
                    },
                    "nine_species_deleaked": {
                        "species_set": "nine",
                        "execution": "derived",
                        "source_cell": "nine_species",
                        "precursor_match_mode": "window",
                        "mgf_dir": "curated/nine_species_deleaked/mgf",
                        "hdf_dir": "curated/nine_species_deleaked/hdf",
                    },
                },
            }
        )
    )
    models = tmp_path / "models.yaml"
    models.write_text(
        yaml.safe_dump(
            {
                "models": {
                    name: {
                        "kind": "competitor",
                        "tier": 1,
                        "output_format": "csv",
                        "score_sub": "instanovo",
                        "env": "rival",
                        "checkpoint": None,
                        "applicable_cells": ["nine_species", "nine_species_deleaked"] if name == "ModelA" else [],
                    }
                    for name in ("ModelA", "ModelB")
                }
            }
        )
    )
    return datasets, models, caches


def _build_registered_arguments(registered_benchmark):
    datasets, models, _caches = registered_benchmark
    return ["build-registered", "nine_species_deleaked", "--datasets", str(datasets), "--models", str(models)]


def test_registered_benchmark_excludes_only_the_declared_models_training_peptides(
    tmp_path, registered_benchmark, benchmark_inputs
):
    source_mgf_dir, source_hdf_dir = benchmark_inputs
    original_mgf = (source_mgf_dir / "species.mgf").read_bytes()
    original_hdf = (source_hdf_dir / "species.hdf").read_bytes()

    result = runner.invoke(app, _build_registered_arguments(registered_benchmark))

    assert result.exit_code == 0, result.exception
    output = (tmp_path / "curated/nine_species_deleaked/mgf/species.mgf").read_text()
    assert "SEQ=PEPTIDE\n" not in output
    assert "SEQ=PEPTLDEK\n" in output
    assert "SCANS=0\n" in output
    assert (source_mgf_dir / "species.mgf").read_bytes() == original_mgf
    assert (source_hdf_dir / "species.hdf").read_bytes() == original_hdf
    with h5py.File(tmp_path / "curated/nine_species_deleaked/hdf/species.hdf", "r") as handle:
        assert handle["library/precursor_df/isolation_window_target_mz"][:].tolist() == [700.0]
        assert handle["library/precursor_df/charge_observed"][:].tolist() == [3]
        assert handle["library/fragment_df/mz"][:].tolist() == [200.0]
    metadata = json.loads((tmp_path / "manifests/nine_species_deleaked/metadata.json").read_text())
    assert metadata["retained"] == 1
    assert metadata["exclusion_models"] == ["ModelA"]
    assert Path(metadata["exclusion_paths"][-1]).name == "ModelA.txt"
    assert "ModelB.txt" not in {Path(path).name for path in metadata["exclusion_paths"]}


@pytest.mark.parametrize("rejection", ["empty_peaks", "unknown_charge"])
def test_registered_benchmark_rejects_reference_losses_unrelated_to_training_overlap(
    tmp_path, registered_benchmark, benchmark_inputs, rejection
):
    source_mgf_dir, _source_hdf_dir = benchmark_inputs
    source_mgf = source_mgf_dir / "species.mgf"
    _write_source_mgf(source_mgf)
    if rejection == "unknown_charge":
        source_mgf.write_text(
            source_mgf.read_text().replace(
                "CHARGE=2+\nRTINSECONDS=14.0\nEND IONS", "RTINSECONDS=14.0\n150.0 15.0\nEND IONS"
            )
        )

    result = runner.invoke(app, _build_registered_arguments(registered_benchmark))

    assert result.exit_code != 0
    assert "cannot discard parser-rejected reference spectra" in str(result.exception)
    assert not (tmp_path / "curated").exists()


@pytest.mark.parametrize(
    ("defect", "message"),
    [("missing_record", "missing=['ModelA']"), ("missing_cache", "unreadable"), ("models", "assignments changed")],
)
def test_registered_benchmark_requires_complete_selected_training_corpora(
    tmp_path, registered_benchmark, defect, message
):
    _datasets, _models, caches = registered_benchmark
    manifest = caches / "manifest.json"
    entries = json.loads(manifest.read_text())
    if defect == "missing_record":
        entries = entries[1:]
    elif defect == "missing_cache":
        (caches / "ModelA.txt").unlink()
    else:
        entries[0]["models"].append("OtherModel")
    manifest.write_text(json.dumps(entries))

    result = runner.invoke(app, _build_registered_arguments(registered_benchmark))

    assert result.exit_code != 0
    assert message in str(result.exception)
    assert not (tmp_path / "curated").exists()


@pytest.mark.parametrize("benchmark", ["nine_species", "nine_species_deleaked"])
def test_registered_benchmark_requires_matching_decoding_conditions(tmp_path, registered_benchmark, benchmark):
    datasets, _models, _caches = registered_benchmark
    config = yaml.safe_load(datasets.read_text())
    config["cells"][benchmark]["precursor_match_mode"] = "ppm"
    datasets.write_text(yaml.safe_dump(config))

    result = runner.invoke(app, _build_registered_arguments(registered_benchmark))

    assert result.exit_code != 0
    assert "source and derived precursor decoding conditions must agree" in str(result.exception)
    assert not (tmp_path / "curated").exists()


@pytest.mark.parametrize("field", ["precursor_mz_observed", "charge_observed", "isolation_window_target_mz"])
def test_registered_benchmark_requires_prepared_acquisition_inputs(
    tmp_path, registered_benchmark, benchmark_inputs, field
):
    _source_mgf, source_hdf = benchmark_inputs
    with h5py.File(source_hdf / "species.hdf", "r+") as handle:
        del handle[f"library/precursor_df/{field}"]

    result = runner.invoke(app, _build_registered_arguments(registered_benchmark))

    assert result.exit_code != 0
    assert "missing acquisition" in str(result.exception)
    assert not (tmp_path / "curated").exists()


def test_registered_subset_retains_unknown_charge_reference_spectra(tmp_path, registered_benchmark, benchmark_inputs):
    mgf_dir, hdf_dir = benchmark_inputs
    source_mgf = mgf_dir / "species.mgf"
    source_mgf.write_text(source_mgf.read_text().replace("CHARGE=3+", "CHARGE=0+"))
    with h5py.File(hdf_dir / "species.hdf", "r+") as handle:
        precursor = handle["library/precursor_df"]
        precursor["charge"][1] = 0
        precursor["charge_observed"][1] = 0
        for name in (
            "isolation_window_target_mz",
            "isolation_window_lower_offset",
            "isolation_window_upper_offset",
        ):
            precursor[name][1] = np.nan

    result = runner.invoke(app, _build_registered_arguments(registered_benchmark))

    assert result.exit_code == 0, result.exception
    with h5py.File(tmp_path / "curated/nine_species_deleaked/hdf/species.hdf", "r") as handle:
        assert handle["library/precursor_df/charge"][:].tolist() == [0]
        assert handle["library/precursor_df/sequence"][:].tolist() == [b"PEPTLDEK"]
        assert np.isnan(handle["library/precursor_df/isolation_window_target_mz"][0])
    manifest = pd.read_csv(tmp_path / "manifests/nine_species_deleaked/manifest.csv")
    assert manifest.loc[manifest["retained"], "charge"].tolist() == [0]
