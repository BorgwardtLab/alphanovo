# Copyright 2026 Philip Hartout
"""Verify MetaPTCM mass encoding and reproducible sampling for InstaNovo."""

import json
import multiprocessing
import os
import signal
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from alphabase.constants.atom import MASS_H2O
from alphabase.peptide.mass_calc import calc_b_y_and_peptide_mass
from instanovo.transformer.data import TransformerDataProcessor
from instanovo.utils.residues import ResidueSet
from omegaconf import OmegaConf
from pyarrow import ipc

from experiments.instanovo_metaptcm import convert_data as converter
from experiments.instanovo_metaptcm import train_trial
from experiments.instanovo_metaptcm.conversion_recovery import ConversionInterrupted, read_receipt
from experiments.instanovo_metaptcm.convert_data import (
    build_vocabulary,
    convert_dataset,
    encode_sequence,
)
from experiments.instanovo_metaptcm.recovery_io import exclusive_lock


@pytest.fixture
def vocabulary() -> dict:
    return build_vocabulary()


@pytest.fixture
def empty_source_row() -> dict:
    return {
        "sequence": "HKDATGSLNDFNGGDAMNSDELLIHECDVLIPCALGGVLNK",
        "mods": "Carbamidomethyl@C;Carbamidomethyl@C",
        "mod_sites": "27;33",
        "charge": 5,
        "precursor_mz": 882.8218005874702,
        "precursor_mz_observed": 883.2235717773438,
        "mzs": [],
        "intensities": [],
        "spec_idx": 58275,
        "metadata_project_name": "mergner_2020",
        "metadata_raw_name": "01747_E03_P018218_S00_I00_N21_R1",
        "observed_noise_match_level": "original",
        "peptdeep_backbone_status": "unchanged_original",
    }


@pytest.fixture
def native_processing(vocabulary: dict) -> tuple:
    config = OmegaConf.create(
        {
            "max_charge": 10,
            "residues": {"residues": vocabulary["residues"]},
            "model": {
                "n_peaks": 200,
                "min_mz": 50.0,
                "max_mz": 2500.0,
                "min_intensity": 0.01,
                "remove_precursor_tol": 2.0,
            },
        }
    )
    residue_set = ResidueSet(vocabulary["residues"])
    processor = TransformerDataProcessor(
        residue_set,
        n_peaks=config.model.n_peaks,
        min_mz=config.model.min_mz,
        max_mz=config.model.max_mz,
        min_intensity=config.model.min_intensity,
        remove_precursor_tol=config.model.remove_precursor_tol,
        reverse_peptide=True,
        annotated=True,
        return_str=False,
        add_eos=True,
        use_spectrum_utils=False,
        metadata_columns=[],
    )
    return config, residue_set, processor


def conversion_task(tmp_path: Path, vocabulary: dict) -> converter.ConversionTask:
    return converter.ConversionTask(
        source=tmp_path / "source.arrow",
        output=tmp_path / "converted.parquet",
        split="train",
        group="",
        rows=1,
        seed=42,
        vocabulary=vocabulary,
    )


def test_exact_empty_source_record_uses_native_dummy_without_changing_arrays(
    tmp_path: Path,
    vocabulary: dict,
    empty_source_row: dict,
    native_processing: tuple,
) -> None:
    row, _, _ = converter._convert_row(conversion_task(tmp_path, vocabulary), 20803, empty_source_row)
    assert row["mz_array"] == row["intensity_array"] == []
    assert row["source_empty_spectrum"] is True
    assert row["source_intensity_max"] is None
    assert row["source_row"] == 20803
    assert row["source_spec_idx"] == 58275
    assert row["mods"] == empty_source_row["mods"]
    assert row["mod_sites"] == empty_source_row["mod_sites"]
    assert row["precursor_mz"] == empty_source_row["precursor_mz_observed"]
    assert row["precursor_mz_theoretical"] == empty_source_row["precursor_mz"]
    config, residue_set, processor = native_processing
    assert torch.equal(processor.process_row(row)["spectra"], torch.tensor([[0.0, 1.0]]))
    assert train_trial.check_row(row, residue_set, processor, config) == (41, 1, "empty_input")


@pytest.mark.parametrize(
    "peaks",
    [
        ([100.0], []),
        ([], [1.0]),
        ([float("nan")], [1.0]),
        ([100.0], [float("inf")]),
        ([100.0], [-1.0]),
        ([100.0], [0.0]),
    ],
)
def test_empty_support_keeps_malformed_and_all_zero_nonempty_spectra_invalid(
    tmp_path: Path,
    vocabulary: dict,
    empty_source_row: dict,
    native_processing: tuple,
    peaks: tuple,
) -> None:
    mzs, intensities = peaks
    original = {**empty_source_row, "mzs": mzs, "intensities": intensities}
    with pytest.raises(ValueError):
        converter._convert_row(conversion_task(tmp_path, vocabulary), 0, original)
    row, _, _ = converter._convert_row(conversion_task(tmp_path, vocabulary), 0, empty_source_row)
    row.update(mz_array=mzs, intensity_array=intensities)
    config, residue_set, processor = native_processing
    with pytest.raises(ValueError):
        train_trial.check_row(row, residue_set, processor, config)


@pytest.mark.parametrize(
    ("field", "value"),
    [("charge", 0), ("precursor_mz_observed", 0.0), ("precursor_mz_observed", float("inf"))],
)
def test_empty_source_still_requires_valid_precursor(
    tmp_path: Path,
    vocabulary: dict,
    empty_source_row: dict,
    field: str,
    value: float,
) -> None:
    with pytest.raises(ValueError, match="precursor"):
        converter._convert_row(conversion_task(tmp_path, vocabulary), 0, {**empty_source_row, field: value})


def test_terminal_and_residue_modifications_preserve_mass(vocabulary: dict) -> None:
    sequence, tokens = encode_sequence(
        "QCM",
        "Acetyl@Protein_N-term;Gln->pyro-Glu@Q^Any_N-term;Carbamidomethyl@C;Oxidation@M;Amidated@Any_C-term",
        "0;1;2;3;-1",
        vocabulary,
    )
    assert sequence.startswith("[MP:")
    assert len(tokens) == 4
    assert tokens[sequence[sequence.rfind("M[MP:") :]]["labels"] == ["Amidated@Any_C-term", "Oxidation@M"]
    expected = sum(vocabulary["amino_acids"][aa] for aa in "QCM") + sum(
        vocabulary["labels"][label]["delta_mass"]
        for label in (
            "Acetyl@Protein_N-term",
            "Gln->pyro-Glu@Q^Any_N-term",
            "Carbamidomethyl@C",
            "Oxidation@M",
            "Amidated@Any_C-term",
        )
    )
    assert sum(details["mass"] for details in tokens.values()) == pytest.approx(expected, abs=1e-10)
    assert (
        "[3.1.0]"
        not in encode_sequence(
            "P",
            "Pro->(1S,3S,5S)-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P",
            "1",
            vocabulary,
        )[0]
    )


def test_invalid_modification_site_fails(vocabulary: dict) -> None:
    with pytest.raises(ValueError, match="does not match residue"):
        encode_sequence("ACM", "Oxidation@M", "1", vocabulary)


@pytest.mark.parametrize(
    ("sequence", "label", "site"),
    [("MELLTALLR", "Met->Hse@M^Any_C-term", 1), ("AQM", "Gln->pyro-Glu@Q^Any_N-term", 2)],
)
def test_terminal_specificity_annotation_preserves_recorded_residue_site_and_mass(
    vocabulary: dict, sequence: str, label: str, site: int
) -> None:
    encoded, tokens = encode_sequence(sequence, label, str(site), vocabulary)
    token = f"{sequence[site - 1]}[MP:{vocabulary['labels'][label]['id']}]"
    assert encoded == sequence[: site - 1] + token + sequence[site:]
    assert tokens[token]["labels"] == [label]
    residue_masses = [vocabulary["amino_acids"][aa] for aa in sequence]
    residue_masses[site - 1] = tokens[token]["mass"]
    b_masses, _, peptide_mass = calc_b_y_and_peptide_mass(sequence, [label], [site])
    np.testing.assert_allclose(np.cumsum(residue_masses)[:-1], b_masses, rtol=0.0, atol=1e-10)
    assert sum(residue_masses) + MASS_H2O == pytest.approx(peptide_mass, abs=1e-10)


@pytest.mark.parametrize("site", [0, -1, 2, 10])
def test_terminal_specificity_label_still_requires_matching_in_bounds_residue(vocabulary: dict, site: int) -> None:
    with pytest.raises(ValueError, match="does not match residue"):
        encode_sequence("MELLTALLR", "Met->Hse@M^Any_C-term", str(site), vocabulary)


@pytest.mark.parametrize("label", ["Acetyl@Any_N-term", "Amidated@Any_C-term"])
def test_bare_terminal_labels_keep_terminal_site_validation(vocabulary: dict, label: str) -> None:
    with pytest.raises(ValueError, match="terminal label"):
        encode_sequence("MELLTALLR", label, "1", vocabulary)


def write_source(path: Path, batches: list[list[dict]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.Table.from_pylist(batches[0]).schema
    with path.open("wb") as handle, ipc.new_stream(handle, schema) as writer:
        for rows in batches:
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))


@pytest.fixture
def source_root(tmp_path: Path) -> Path:
    root = tmp_path / "source"
    rows = [
        {
            "sequence": "ACM",
            "mods": "Oxidation@M",
            "mod_sites": "3",
            "charge": 2,
            "precursor_mz": 999.0,
            "precursor_mz_observed": 501.5 + index,
            "mzs": [100.0, 200.0, 300.0],
            "intensities": [4.0, 25.0, 100.0],
            "spec_idx": index,
            "metadata_project_name": "tiny",
            "metadata_raw_name": "test",
        }
        for index in range(20)
    ]
    for index in range(3):
        write_source(root / "train_peptdeep_bootstrap_5" / f"data-{index:05d}-of-00003.arrow", [rows[:10], rows[10:]])
    write_source(root / "validation_deleaked_by_species" / "Species" / "data-00000-of-00001.arrow", [rows[:3]])
    (root / "dataset_dict.json").write_text(
        json.dumps({"splits": {"train_peptdeep_bootstrap_5": {"num_examples": 60}}})
    )
    return root


def test_sampling_preserves_rows_observed_precursor_and_linear_intensity(source_root: Path, tmp_path: Path) -> None:
    output = tmp_path / "first"
    first = convert_dataset(
        source_root, output, shard_count=2, rows_per_shard=8, validation_rows_per_shard=2, workers=1, seed=42
    )
    second = convert_dataset(
        source_root,
        tmp_path / "second",
        shard_count=2,
        rows_per_shard=8,
        validation_rows_per_shard=2,
        workers=1,
        seed=42,
    )
    assert first["rows"] == {"train": 16, "validation": 2}
    assert [item["sample_index_sha256"] for item in first["files"]] == [
        item["sample_index_sha256"] for item in second["files"]
    ]
    table = pq.read_table(first["files"][0]["output_path"])
    assert table["source_row"].to_pylist() == sorted(table["source_row"].to_pylist())
    assert any(index >= 10 for index in table["source_row"].to_pylist())
    assert table["precursor_mz"].to_pylist() == [501.5 + index for index in table["source_spec_idx"].to_pylist()]
    np.testing.assert_allclose(table["intensity_array"][0].as_py(), [0.04, 0.25, 1.0])
    assert table["mz_array"][0].as_py() == [100.0, 200.0, 300.0]
    assert table["mods"][0].as_py() == "Oxidation@M"
    assert len(set(table["spectrum_id"].to_pylist())) == table.num_rows
    assert first["files"][-1]["group"] == "Species"
    with pytest.raises(FileExistsError, match="must be empty"):
        convert_dataset(source_root, output, workers=1)


def filesystem_snapshot(root: Path) -> dict:
    paths = [root, *sorted(root.rglob("*"))]
    return {
        str(path.relative_to(root)): (
            path.lstat().st_mode,
            path.lstat().st_size,
            path.lstat().st_mtime_ns,
            path.read_bytes() if path.is_file() else None,
        )
        for path in paths
    }


@pytest.mark.parametrize("location", ["source", "descendant", "ancestor", "validation", "symlink"])
def test_output_overlap_rejected_before_any_filesystem_mutation(
    location: str, source_root: Path, tmp_path: Path
) -> None:
    validation_root = source_root / "validation_deleaked_by_species"
    output = source_root
    if location == "descendant":
        output = source_root / "new" / "output"
    elif location == "ancestor":
        output = tmp_path
    elif location == "validation":
        external_validation = tmp_path / "external_validation"
        validation_root.rename(external_validation)
        validation_root = external_validation
        output = validation_root / "new" / "output"
    elif location == "symlink":
        alias = tmp_path / "source_alias"
        alias.symlink_to(source_root, target_is_directory=True)
        output = alias / "new" / "output"
    before = filesystem_snapshot(tmp_path)
    with pytest.raises(ValueError, match="overlaps read-only source tree"):
        convert_dataset(source_root, output, validation_root=validation_root, workers=1)
    assert filesystem_snapshot(tmp_path) == before


@pytest.fixture
def recovery_options() -> dict:
    return {"shard_count": 2, "rows_per_shard": 20, "validation_rows_per_shard": 20, "workers": 1, "seed": 42}


@pytest.fixture
def source_with_combinations(source_root: Path) -> Path:
    for path in sorted(source_root.rglob("*.arrow")):
        with path.open("rb") as handle:
            rows = ipc.open_stream(handle).read_all().to_pylist()
        for index, row in enumerate(rows):
            if index % 2:
                row.update(sequence="ACS", mods="Phospho@S;Amidated@Any_C-term", mod_sites="3;-1")
            else:
                row.update(mods="Oxidation@M;Amidated@Any_C-term", mod_sites="3;-1")
        write_source(path, [rows])
    return source_root


@pytest.fixture
def source_with_terminal_site_annotations(source_root: Path) -> Path:
    annotations = [
        ("MELLTALLR", "Met->Hse@M^Any_C-term", "1"),
        ("AQM", "Gln->pyro-Glu@Q^Any_N-term", "2"),
        ("QM", "Gln->pyro-Glu@Q^Any_N-term", "1"),
        ("M", "Met->Hse@M^Any_C-term", "1"),
    ]
    for path in sorted(source_root.rglob("*.arrow")):
        with path.open("rb") as handle:
            rows = ipc.open_stream(handle).read_all().to_pylist()
        for index, row in enumerate(rows):
            sequence, mods, sites = annotations[index % len(annotations)]
            row.update(sequence=sequence, mods=mods, mod_sites=sites)
        write_source(path, [rows])
    return source_root


@pytest.fixture(params=[False, True], ids=["mixed", "all_empty"])
def source_with_empty_spectra(source_root: Path, empty_source_row: dict, request: pytest.FixtureRequest) -> tuple:
    for path in sorted(source_root.rglob("*.arrow")):
        with path.open("rb") as handle:
            rows = ipc.open_stream(handle).read_all().to_pylist()
        for index, row in enumerate(rows):
            row.update(observed_noise_match_level="original", peptdeep_backbone_status="unchanged_original")
            if request.param or index % 2 == 0:
                spec_idx = row["spec_idx"]
                row.update(empty_source_row)
                row["spec_idx"] = spec_idx
        write_source(path, [rows])
    return source_root, request.param


def scientific_bytes(directory: Path) -> dict[str, bytes]:
    paths = [*sorted(directory.rglob("*.parquet")), directory / "residues.yaml", directory / "vocabulary.json"]
    return {str(path.relative_to(directory)): path.read_bytes() for path in paths}


def assert_empty_rows_and_native_dummy_audit(manifest: dict, config: object) -> None:
    dummy_count = 0
    for result in manifest["files"]:
        table = pq.read_table(result["output_path"])
        assert table.schema.field("source_empty_spectrum").type == pa.bool_()
        assert table.schema.field("source_intensity_max").type == pa.float64()
        assert table.schema.field("source_intensity_max").nullable
        assert table.schema.field("mz_array").type == pa.list_(pa.float32())
        assert table.schema.field("intensity_array").type == pa.list_(pa.float32())
        empty_rows = [row for row in table.to_pylist() if row["source_empty_spectrum"]]
        assert len(empty_rows) == result["source_empty_spectrum_count"]
        for row in empty_rows:
            assert row["mz_array"] == row["intensity_array"] == []
            assert row["source_intensity_max"] is None
        audit = train_trial.check_shard(Path(result["output_path"]), OmegaConf.to_container(config, resolve=True))
        assert audit["rows"] == table.num_rows
        assert audit["native_dummy_count"] == len(empty_rows)
        assert audit["native_dummy_reason_histogram"] == {"empty_input": len(empty_rows)}
        assert {row["spectrum_id"] for row in audit["native_dummy_spectra"]} == {
            row["spectrum_id"] for row in empty_rows
        }
        dummy_count += audit["native_dummy_count"]
    assert dummy_count == manifest["source_empty_spectrum_count"]


def test_empty_spectra_preserve_schema_provenance_and_audit_through_conversion_resume(
    source_with_empty_spectra: tuple,
    recovery_options: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    native_processing: tuple,
) -> None:
    source, all_empty = source_with_empty_spectra
    source_before = filesystem_snapshot(source)
    expected_dir, output = tmp_path / "uninterrupted", tmp_path / "resumed"
    expected = convert_dataset(source, expected_dir, **recovery_options)
    real_write = converter.write_receipt

    def interrupt_second_receipt(path: Path, payload: dict) -> None:
        if path.parent.name == "shards" and path.stem == "000001":
            raise ConversionInterrupted("Injected empty-source conversion interruption")
        real_write(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(converter, "write_receipt", interrupt_second_receipt)
        with pytest.raises(ConversionInterrupted):
            convert_dataset(source, output, **recovery_options)
    manifest = convert_dataset(source, output, resume=True, **recovery_options)
    assert manifest["rows"] == {"train": 40, "validation": 3}
    assert manifest["source_empty_spectrum_count"] == (43 if all_empty else 22)
    assert manifest["source_empty_spectrum_count"] == expected["source_empty_spectrum_count"]
    assert manifest["source_intensity_max_range"] == (None if all_empty else [100.0, 100.0])
    assert all(
        result["source_intensity_max_range"] == manifest["source_intensity_max_range"] for result in manifest["files"]
    )
    assert_original_annotations_and_integer_audit(manifest)
    assert_empty_rows_and_native_dummy_audit(manifest, native_processing[0])
    assert scientific_bytes(output) == scientific_bytes(expected_dir)
    assert filesystem_snapshot(source) == source_before
    assert convert_dataset(source, output, resume=True, **recovery_options) == manifest


def assert_original_annotations_and_integer_audit(manifest: dict) -> None:
    for result in manifest["files"]:
        with Path(result["source_path"]).open("rb") as handle:
            source_rows = ipc.open_stream(handle).read_all().to_pylist()
        table = pq.read_table(result["output_path"])
        column = "terminal_specificity_site_mismatch_count"
        assert table.schema.field(column).type == pa.int64()
        assert sum(table[column].to_pylist()) == result[column]
        for row in table.to_pylist():
            original = source_rows[row["source_row"]]
            assert row["unmodified_sequence"] == original["sequence"]
            assert row["mods"] == original["mods"]
            assert row["mod_sites"] == original["mod_sites"]
            assert row["source_spec_idx"] == original["spec_idx"]


def test_terminal_specificity_audit_is_lossless_and_survives_interruption_and_resume(
    source_with_terminal_site_annotations: Path,
    recovery_options: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_before = filesystem_snapshot(source_with_terminal_site_annotations)
    expected_dir, output = tmp_path / "uninterrupted", tmp_path / "resumed"
    expected = convert_dataset(source_with_terminal_site_annotations, expected_dir, **recovery_options)
    real_write = converter.write_receipt

    def interrupt_second_receipt(path: Path, payload: dict) -> None:
        if path.parent.name == "shards" and path.stem == "000001":
            raise ConversionInterrupted("Injected terminal-annotation conversion interruption")
        real_write(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(converter, "write_receipt", interrupt_second_receipt)
        with pytest.raises(ConversionInterrupted):
            convert_dataset(source_with_terminal_site_annotations, output, **recovery_options)
    receipt = read_receipt(output / ".recovery" / "shards" / "000000.json")["result"]
    committed = Path(receipt["output_path"])
    committed_mtime = committed.stat().st_mtime_ns
    assert receipt["terminal_specificity_site_mismatch_count"] == 10
    manifest = convert_dataset(source_with_terminal_site_annotations, output, resume=True, **recovery_options)
    assert manifest["rows"] == {"train": 40, "validation": 3}
    assert manifest["terminal_specificity_site_mismatch_count"] == 22
    assert manifest["terminal_specificity_site_mismatch_rows"] == 22
    assert manifest["terminal_specificity_site_mismatch_labels"] == {
        "Met->Hse@M^Any_C-term": 11,
        "Gln->pyro-Glu@Q^Any_N-term": 11,
    }
    assert (
        manifest["terminal_specificity_site_mismatch_labels"] == expected["terminal_specificity_site_mismatch_labels"]
    )
    assert_original_annotations_and_integer_audit(manifest)
    assert committed.stat().st_mtime_ns == committed_mtime
    assert scientific_bytes(output) == scientific_bytes(expected_dir)
    assert filesystem_snapshot(source_with_terminal_site_annotations) == source_before
    before = scientific_bytes(output)
    assert convert_dataset(source_with_terminal_site_annotations, output, resume=True, **recovery_options) == manifest
    assert scientific_bytes(output) == before


def test_resume_reconstructs_combination_vocabulary_and_reuses_completed_shards(
    source_with_combinations: Path,
    recovery_options: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_dir, output = tmp_path / "uninterrupted", tmp_path / "resumed"
    convert_dataset(source_with_combinations, expected_dir, **recovery_options)
    real_write = converter.write_receipt

    def interrupt_second_receipt(path: Path, payload: dict) -> None:
        if path.parent.name == "shards" and path.stem == "000001":
            raise ConversionInterrupted("Injected interruption after atomic Parquet publication")
        real_write(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(converter, "write_receipt", interrupt_second_receipt)
        with pytest.raises(ConversionInterrupted):
            convert_dataset(source_with_combinations, output, **recovery_options)
    receipts = sorted((output / ".recovery" / "shards").glob("*.json"))
    assert len(receipts) == 1
    committed = Path(read_receipt(receipts[0])["result"]["output_path"])
    before = committed.stat().st_mtime_ns
    converted = []
    real_sample = converter._sample_source

    def record_sample(task: converter.ConversionTask):
        converted.append(str(task.source))
        return real_sample(task)

    monkeypatch.setattr(converter, "_sample_source", record_sample)
    manifest = convert_dataset(source_with_combinations, output, resume=True, **recovery_options)
    assert committed.stat().st_mtime_ns == before
    assert len(converted) == 2
    assert manifest["rows"] == {"train": 40, "validation": 3}
    assert scientific_bytes(output) == scientific_bytes(expected_dir)
    vocabulary = json.loads((output / "vocabulary.json").read_text())
    assert sum(len(details["labels"]) == 2 for details in vocabulary["tokens"].values()) == 2


def test_resume_accepts_fresh_and_completed_outputs_without_rewriting(
    source_root: Path,
    recovery_options: dict,
    tmp_path: Path,
) -> None:
    output = tmp_path / "data"
    original = convert_dataset(source_root, output, resume=True, **recovery_options)
    before = scientific_bytes(output)
    mtimes = {str(path): path.stat().st_mtime_ns for path in output.rglob("*.parquet")}
    again = convert_dataset(source_root, output, resume=True, **recovery_options)
    assert again == original
    assert scientific_bytes(output) == before
    assert {str(path): path.stat().st_mtime_ns for path in output.rglob("*.parquet")} == mtimes


@pytest.mark.parametrize("changed", ["source", "settings", "vocabulary", "output", "receipt"])
def test_resume_rejects_changed_frozen_inputs_or_committed_artifacts(
    changed: str,
    source_root: Path,
    recovery_options: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "data"
    manifest = convert_dataset(source_root, output, **recovery_options)
    options = dict(recovery_options)
    if changed == "source":
        path = Path(manifest["files"][0]["source_path"])
        before = path.stat()
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 1
        path.write_bytes(data)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif changed == "settings":
        options["seed"] += 1
    elif changed == "vocabulary":
        original = build_vocabulary()
        original["amino_acids"]["A"] += 0.1
        monkeypatch.setattr(converter, "build_vocabulary", lambda: original)
    elif changed == "output":
        path = Path(manifest["files"][0]["output_path"])
        path.write_bytes(path.read_bytes() + b"corrupt")
    else:
        path = output / ".recovery" / "shards" / "000000.json"
        envelope = json.loads(path.read_text())
        envelope["payload"]["result"]["rows"] += 1
        path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match=r"changed|Changed|Invalid|Corrupt"):
        convert_dataset(source_root, output, resume=True, **options)


def test_conversion_excludes_another_coordinator(source_root: Path, recovery_options: dict, tmp_path: Path) -> None:
    output = tmp_path / "data"
    with exclusive_lock(output / ".conversion.lock"), pytest.raises(RuntimeError, match="Another process owns"):
        convert_dataset(source_root, output, resume=True, **recovery_options)
    assert not (output / ".recovery" / "plan.json").exists()


def kill_during_parquet_write(source: Path, output: Path, options: dict, started) -> None:
    def partial_write(table: pa.Table, where: Path, **kwargs) -> None:
        writer = pq.ParquetWriter(where, table.schema, compression=kwargs["compression"])
        writer.write_table(table.slice(0, 1))
        started.set()
        time.sleep(30)
        writer.close()

    converter.pq.write_table = partial_write
    convert_dataset(source, output, resume=True, **options)


def test_sigkill_during_parquet_write_leaves_recomputable_orphan(
    source_root: Path,
    recovery_options: dict,
    tmp_path: Path,
) -> None:
    context = multiprocessing.get_context("fork")
    started = context.Event()
    output = tmp_path / "killed"
    process = context.Process(target=kill_during_parquet_write, args=(source_root, output, recovery_options, started))
    process.start()
    try:
        assert started.wait(15)
        assert not list((output / "train").glob("*.parquet"))
        process.kill()
        process.join(5)
        assert process.exitcode == -signal.SIGKILL
    finally:
        if process.is_alive():
            process.kill()
            process.join(5)
    assert list((output / "train").glob(".*.tmp"))
    convert_dataset(source_root, output, resume=True, **recovery_options)
    uninterrupted = tmp_path / "uninterrupted"
    convert_dataset(source_root, uninterrupted, **recovery_options)
    assert scientific_bytes(output) == scientific_bytes(uninterrupted)
    assert not list((output / "train").glob(".*.tmp"))


def signal_cli_during_write(source: Path, output: Path, options: dict, started, release) -> None:
    real_write = converter.pq.write_table

    def gated_write(table: pa.Table, where: Path, **kwargs) -> None:
        real_write(table, where, **kwargs)
        started.set()
        assert release.wait(20)

    converter.pq.write_table = gated_write
    arguments = ["--source-root", str(source), "--output-dir", str(output), "--resume"]
    for key, value in options.items():
        arguments.extend(["--" + key.replace("_", "-"), str(value)])
    converter.app(args=arguments, prog_name="converter recovery test")


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGUSR1])
def test_signal_commits_inflight_shards_and_cli_returns_resume_status(
    signum: int,
    source_root: Path,
    recovery_options: dict,
    tmp_path: Path,
) -> None:
    context = multiprocessing.get_context("fork")
    started, release = context.Event(), context.Event()
    options = {**recovery_options, "workers": 2}
    output = tmp_path / "signalled"
    process = context.Process(target=signal_cli_during_write, args=(source_root, output, options, started, release))
    process.start()
    try:
        assert started.wait(15)
        os.kill(process.pid, signum)
        for _ in range(500):
            if (output / ".recovery" / "stop.json").exists():
                break
            time.sleep(0.01)
        assert (output / ".recovery" / "stop.json").exists()
        release.set()
        process.join(10)
        assert process.exitcode == 75
    finally:
        release.set()
        if process.is_alive():
            process.kill()
            process.join(5)
    receipts = list((output / ".recovery" / "shards").glob("*.json"))
    assert receipts
    assert not (output / "conversion_manifest.json").exists()
    convert_dataset(source_root, output, resume=True, **options)
    uninterrupted = tmp_path / "uninterrupted"
    convert_dataset(source_root, uninterrupted, **options)
    assert scientific_bytes(output) == scientific_bytes(uninterrupted)
