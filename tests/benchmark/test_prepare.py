"""Prepared formats preserve entries, chemistry and shared cohort selection."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from alphabase.spectral_library.flat import SpecLibFlat
from typer.testing import CliRunner

from alphanovo.peptides import reference_residue_masses
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from experiments.benchmark.evaluation import ENTRY_KEYS, align_predictions, load_references
from experiments.benchmark.prepare import (
    CohortSelection,
    _fragment_indices,
    app,
    prepare,
    set_model_precursor_mz,
    write_prepared_inputs,
)
from experiments.benchmark.scoring import score_predictions
from experiments.benchmark.spectrum_identity import iter_mgf_metadata


@pytest.fixture
def prepared_config(tmp_path, monkeypatch):
    monkeypatch.setattr("experiments.benchmark.prepare.configure_logging", lambda *_args: None)
    for name in ("first", "second"):
        labels = ["PEPTIDE", "ACDE", "PEPTIDE"] if name == "first" else ["M[Oxidation]PEP"]
        (tmp_path / f"{name}.mgf").write_text(
            "".join(
                f"BEGIN IONS\nTITLE=7\nSCANS=7\nSOURCE_FILE={name}.raw\nSOURCE_SPECTRUM_ID=0007\n"
                f"SEQ={label}\nPEPMASS=500.125\nCHARGE=2+\nRTINSECONDS=12\n"
                "100.123456789 10.25\n200.25 20.125\nEND IONS\n"
                for label in labels
            )
        )
    (tmp_path / "exclude.txt").write_text("")
    config = {
        "output_dir": "prepared",
        "inputs": [
            {
                "path": f"{name}.mgf",
                "dataset": "test",
                "species": "mouse",
                "name": name,
                "rt_unit": "seconds",
                "exclusions": ["exclude.txt"],
            }
            for name in ("first", "second")
        ],
    }
    path = tmp_path / "prepare.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(params=[np.float32, np.float64])
def fragment_library(request):
    library = SpecLibFlat()
    library._precursor_df = pd.DataFrame(
        {
            "spec_idx": [2, 0, 2],
            "source_file": "run.raw",
            "source_spectrum_id": ["2", "0", "2"],
            "sequence": ["ACDE", "PEPTIDE", "MPEP"],
            "mods": "",
            "mod_sites": "",
            "charge": 2,
            "precursor_mz_observed": 500.0,
            "rt": 10.0,
            "flat_frag_start_idx": np.asarray([5, 0, 5], dtype=np.uint32),
            "flat_frag_stop_idx": np.asarray([6, 2, 6], dtype=np.uint32),
        },
        index=[10, 2, 15],
    )
    library._fragment_df = pd.DataFrame(
        {
            "mz": np.asarray([100.123456789, 200.25, 300.0, 400.0, 500.0, 600.125], dtype=request.param),
            "intensity": np.asarray([10.125, 20.5, 30.0, 40.0, 50.0, 60.25], dtype=request.param),
            "frag_charge": np.asarray([1, 2, 1, 2, 1, 2], dtype=np.int8),
        }
    )
    return library


def test_fragment_assembly_preserves_reordered_and_repeated_spectra(fragment_library, tmp_path):
    fragment_library.precursor_df["precursor_mz"] = [467.243893, 500.0, 467.735074]
    fragment_library.precursor_df["precursor_mz_observed"] = [467.2445, 500.125, 467.2445]
    original = fragment_library.precursor_df.copy()
    references, mapping = write_prepared_inputs(
        fragment_library,
        tmp_path,
        dataset="test",
        species="mouse",
        name="selected",
        rt_unit="seconds",
        excluded_backbones=set(),
        selection=CohortSelection(),
    )
    prepared = SpecLibFlat()
    prepared.load_hdf(str(tmp_path / "selected.hdf"))

    expected_peaks = fragment_library.fragment_df.iloc[[5, 0, 1, 5]].reset_index(drop=True)
    assert set(prepared.fragment_df) == set(expected_peaks)
    pd.testing.assert_frame_equal(prepared.fragment_df[expected_peaks.columns], expected_peaks)
    expected = pd.DataFrame({"flat_frag_start_idx": [0, 1, 3], "flat_frag_stop_idx": [1, 3, 4]}, dtype=np.uint32)
    pd.testing.assert_frame_equal(prepared.precursor_df[expected.columns], expected)
    assert references.source_spectrum_id.tolist() == ["2", "0", "2"]
    assert references.sequence.tolist() == ["ACDE", "PEPTIDE", "MPEP"]
    expected_mz = original.precursor_mz_observed.tolist()
    assert prepared.precursor_df.precursor_mz.tolist() == expected_mz
    assert [float(params["pepmass"]) for params in iter_mgf_metadata(tmp_path / "selected.mgf")] == expected_mz
    assert references.precursor_mz_reference.tolist() == original.precursor_mz.tolist()
    assert prepared.precursor_df.precursor_mz_reference.tolist() == original.precursor_mz.tolist()
    assert mapping.groupby("input_format").size().to_dict() == {"hdf": 3, "mgf": 3}
    pd.testing.assert_frame_equal(fragment_library.precursor_df, original)


@pytest.mark.parametrize("source_ids", [[2, 0, 2], ["0002", "0000", "0002"]])
def test_prepare_maps_declared_hdf_acquisition_columns(fragment_library, source_ids, tmp_path):
    frame = fragment_library.precursor_df.rename(
        columns={"source_file": "acquisition_source", "source_spectrum_id": "acquisition_id"}
    )
    frame["acquisition_id"] = source_ids
    fragment_library._precursor_df = frame
    fragment_library._protein_df = pd.DataFrame()
    source = tmp_path / "source.hdf"
    fragment_library.save_hdf(str(source))
    config = {
        "output_dir": "prepared",
        "inputs": [
            {
                "path": str(source),
                "dataset": "test",
                "species": "mouse",
                "name": "selected",
                "rt_unit": "minutes",
                "exclusions": [],
                "source_identity": {
                    "source_file": "acquisition_source",
                    "source_spectrum_id": "acquisition_id",
                },
            }
        ],
    }
    path = tmp_path / "prepare.yaml"
    path.write_text(yaml.safe_dump(config))
    summary = prepare(path)
    reference = pd.read_parquet(tmp_path / "prepared/references.parquet")
    assert summary == {
        "psms": 3,
        "spectra": 2,
        "selection": [
            {
                "dataset": "test",
                "species": "mouse",
                "psms_input": 3,
                "psms_label_rejected": 0,
                "psms_excluded": 0,
                "backbones_excluded": 0,
                "psms_deduplicated": 0,
                "psms_retained": 3,
            }
        ],
    }
    assert reference.source_file.tolist() == ["run.raw"] * 3
    assert reference.source_spectrum_id.tolist() == [str(value) for value in source_ids]
    assert reference.input_entry_id.tolist() == ["0", "1", "2"]
    assert reference.source_input_entry_id.tolist() == ["2", "0", "2"]
    assert reference.source_input_position.tolist() == [0, 1, 2]
    assert reference.sequence.tolist() == ["ACDE", "PEPTIDE", "MPEP"]
    assert (tmp_path / "prepared/test/mouse/selected.hdf").is_file()
    assert (tmp_path / "prepared/test/mouse/selected.mgf").is_file()


@pytest.mark.parametrize("offsets", [[-1, 2], [1, 1], [0, 7], [0.5, 2], [0, np.nan]])
def test_fragment_assembly_rejects_invalid_offsets(offsets):
    frame = pd.DataFrame([offsets], columns=["flat_frag_start_idx", "flat_frag_stop_idx"])
    with pytest.raises(AssertionError, match="invalid spectrum fragment offsets"):
        _fragment_indices(frame, 6)


def test_prepared_formats_preserve_two_labels_and_overlapping_native_ids(prepared_config, tmp_path):
    summary = prepare(prepared_config)
    assert summary == {
        "psms": 3,
        "spectra": 2,
        "selection": [
            {
                "dataset": "test",
                "species": "mouse",
                "psms_input": 4,
                "psms_label_rejected": 0,
                "psms_excluded": 0,
                "backbones_excluded": 0,
                "psms_deduplicated": 1,
                "psms_retained": 3,
            }
        ],
    }
    output = tmp_path / "prepared"
    references = load_references(yaml.safe_load((output / "references.yaml").read_text())["references"], parent=output)
    assert references.sequence.tolist() == ["PEPTIDE", "ACDE", "MPEP"]
    assert references.input_entry_id.tolist() == ["0", "1", "0"]
    assert references.source_spectrum_id.tolist() == ["0007"] * 3
    mapping = pd.read_parquet(output / "input_mapping.parquet")
    assert all(Path(path).is_file() for path in mapping.native_path)
    assert mapping.native_path.map(lambda path: Path(path).name).tolist() == mapping.native_file.tolist()
    for name in ("first", "second"):
        directory = output / "test/mouse"
        restored = tmp_path / name
        restored.mkdir()
        MGFParser.process_single_file(directory / f"{name}.mgf", restored)
        original, converted = SpecLibFlat(), SpecLibFlat()
        original.load_hdf(str(directory / f"{name}.hdf"))
        converted.load_hdf(str(restored / f"{name}.hdf"))
        columns = ["spec_idx", "sequence", "mods", "mod_sites", "source_file"]
        pd.testing.assert_frame_equal(original.precursor_df[columns], converted.precursor_df[columns])
        assert "source_spectrum_id" not in converted.precursor_df
        assert "SOURCE_SPECTRUM_ID=" not in (directory / f"{name}.mgf").read_text()
        np.testing.assert_array_equal(
            original.fragment_df[["mz", "intensity"]], converted.fragment_df[["mz", "intensity"]]
        )
    assert mapping.groupby(ENTRY_KEYS).input_format.agg(set).tolist() == [{"hdf", "mgf"}] * 3
    prediction = references.iloc[::-1][[*ENTRY_KEYS, "target_masses"]].rename(columns={"target_masses": "pred_masses"})
    path = tmp_path / "predictions.parquet"
    prediction.to_parquet(path, index=False)
    scores = score_predictions(align_predictions(path, references), "AlphaNovo")
    assert scores.is_correct.tolist() == [True, True, True]
    assert scores.backbone_id.tolist() == ["PEPTLDE", "ACDE", "MPEP"]


def test_preparation_requires_observed_precursor_mz():
    frame = pd.DataFrame({"precursor_mz": [500.0]})
    with pytest.raises(ValueError, match="release: precursor_mz_observed is required"):
        set_model_precursor_mz(frame, source="release")


@pytest.mark.parametrize(
    ("excluded", "sequences", "psms_excluded", "backbones_excluded", "psms_deduplicated"),
    [
        ("PEPTIDE", ["ACDE", "MPEP"], 2, 1, 0),
        ("MPEP", ["PEPTIDE", "ACDE"], 1, 1, 1),
        ("AAAA", ["PEPTIDE", "ACDE", "MPEP"], 0, 0, 1),
    ],
)
def test_exclusions_are_applied_once_during_preparation(
    prepared_config, tmp_path, excluded, sequences, psms_excluded, backbones_excluded, psms_deduplicated
):
    (tmp_path / "exclude.txt").write_text(excluded + "\n")
    result = CliRunner().invoke(app, [str(prepared_config)])
    assert result.exit_code == 0, result.exception
    reference = pd.read_parquet(tmp_path / "prepared/references.parquet")
    assert reference.sequence.tolist() == sequences
    summary = json.loads((tmp_path / "prepared/summary.json").read_text())
    assert summary["selection"] == [
        {
            "dataset": "test",
            "species": "mouse",
            "psms_input": 4,
            "psms_label_rejected": 0,
            "psms_excluded": psms_excluded,
            "backbones_excluded": backbones_excluded,
            "psms_deduplicated": psms_deduplicated,
            "psms_retained": len(sequences),
        }
    ]
    with pytest.raises(FileExistsError):
        prepare(prepared_config)


@pytest.mark.parametrize("sequence", ["M[Oxidation]PEP", "peptide", "PEPTIDE/2", "PEPTIDE\t2"])
def test_preparation_rejects_non_bare_exclusion_lines(prepared_config, tmp_path, sequence):
    (tmp_path / "exclude.txt").write_text(sequence + "\n")
    with pytest.raises(ValueError, match="exclusion must be a bare residue sequence"):
        prepare(prepared_config)
    assert not (tmp_path / "prepared").exists()


@pytest.mark.parametrize("input_format", ["mgf", "hdf"])
@pytest.mark.parametrize("label_state", ["missing", "blank", "malformed"])
def test_preparation_rejects_invalid_references_before_selection(prepared_config, tmp_path, input_format, label_state):
    source = tmp_path / "first.mgf"
    if input_format == "mgf":
        replacement = {"missing": "", "blank": "SEQ=\n", "malformed": "SEQ=PEPTIDE[UnknownModification]\n"}
        source.write_text(source.read_text().replace("SEQ=PEPTIDE\n", replacement[label_state], 1))
    else:
        MGFParser.process_single_file(source, tmp_path)
        library = SpecLibFlat()
        library.load_hdf(str(source.with_suffix(".hdf")))
        if label_state == "missing":
            library._precursor_df = library.precursor_df.drop(columns="sequence")
        elif label_state == "blank":
            library._precursor_df.loc[0, "sequence"] = ""
        else:
            library._precursor_df.loc[0, ["mods", "mod_sites"]] = ["Oxidation@M", "1"]
        library.save_hdf(str(source.with_suffix(".hdf")))
        config = yaml.safe_load(prepared_config.read_text())
        config["inputs"][0]["path"] = "first.hdf"
        prepared_config.write_text(yaml.safe_dump(config))
    (tmp_path / "exclude.txt").write_text("PEPTLDE\nACDE\nMPEP\n")

    message = r"Invalid reference peptide label in first, spectrum at index 0"
    if input_format == "mgf" and label_state == "malformed":
        message = r"Invalid peptide label 'PEPTIDE\[UnknownModification\]' in .*first\.mgf, spectrum 7 \(index 0\)"
    with pytest.raises(ValueError, match=message):
        prepare(prepared_config)
    assert not (tmp_path / "prepared").exists()


def test_preparation_retains_sample_and_allele_annotations(prepared_config, tmp_path):
    source = tmp_path / "first.mgf"
    MGFParser.process_single_file(source, tmp_path)
    library = SpecLibFlat()
    library.load_hdf(str(source.with_suffix(".hdf")))
    library._precursor_df = library.precursor_df.assign(sample="patient", hla="A*01:01", dr="DRB1*01:01")
    library.save_hdf(str(source.with_suffix(".hdf")))
    config = yaml.safe_load(prepared_config.read_text())
    config["inputs"][0]["path"] = "first.hdf"
    prepared_config.write_text(yaml.safe_dump(config))
    prepare(prepared_config)
    reference = pd.read_parquet(tmp_path / "prepared/references.parquet")
    annotated = reference.loc[reference.input_file.eq("first.hdf")]
    assert annotated.source_spectrum_id.tolist() == ["7", "7"]
    assert annotated["sample"].tolist() == ["patient", "patient"]
    assert annotated["hla"].tolist() == ["A*01:01", "A*01:01"]
    assert annotated["dr"].tolist() == ["DRB1*01:01", "DRB1*01:01"]


def test_summary_counts_acquisitions_once_across_overlapping_cohorts(prepared_config):
    config = yaml.safe_load(prepared_config.read_text())
    config["inputs"].append({**config["inputs"][0], "species": "overlap"})
    prepared_config.write_text(yaml.safe_dump(config))
    summary = prepare(prepared_config)
    assert summary["psms"] == 5
    assert summary["spectra"] == 2
    assert [entry["psms_retained"] for entry in summary["selection"]] == [3, 2]
    mapping = pd.read_parquet(prepared_config.parent / "prepared/input_mapping.parquet")
    inputs = mapping.loc[mapping.input_format.eq("hdf")]
    assert inputs.native_file.nunique() == 2
    assert inputs.native_path.nunique() == 3
    assert all(Path(path).is_file() for path in inputs.native_path)


@pytest.mark.parametrize("excluded", [False, True])
def test_preparation_skips_empty_files_but_requires_a_nonempty_cohort(prepared_config, tmp_path, excluded):
    config = yaml.safe_load(prepared_config.read_text())
    config["inputs"].append({**config["inputs"][0], "name": "repeat"})
    prepared_config.write_text(yaml.safe_dump(config))
    if excluded:
        (tmp_path / "exclude.txt").write_text("PEPTLDE\nACDE\nMPEP\n")
        with pytest.raises(ValueError, match="retained no PSMs"):
            prepare(prepared_config)
        assert not (tmp_path / "prepared").exists()
    else:
        summary = prepare(prepared_config)
        assert summary["psms"] == 3
        assert summary["spectra"] == 2
        assert summary["selection"][0]["psms_deduplicated"] == 4
        assert not (tmp_path / "prepared/test/mouse/repeat.hdf").exists()


@pytest.mark.parametrize(
    ("label", "sequence", "mods", "sites"),
    [
        ("AM[-29.992806]A", "AMA", "MassShift:-29.992806@M", "2"),
        ("M[Oxidation][+12.345678901]PEP", "MPEP", "Oxidation@M;MassShift:+12.345678901@M", "1;1"),
        ("[Acetyl]-QPEP-[Amidated]", "QPEP", "Acetyl@Any_N-term;Amidated@Any_C-term", "0;-1"),
        ("[-17.027]-QPEP", "QPEP", "Gln->pyro-Glu@Q^Any_N-term", "1"),
        ("S[+79.956815]PEP", "SPEP", "Phospho@S", "1"),
        ("S[Sulfo]PEP", "SPEP", "Sulfo@S", "1"),
        ("AK[GG]", "AK", "GG@K", "2"),
    ],
)
def test_preparation_round_trip_keeps_converted_reference_chemistry(
    prepared_config, tmp_path, label, sequence, mods, sites
):
    source = tmp_path / "first.mgf"
    source.write_text(source.read_text().replace("SEQ=PEPTIDE", f"SEQ={label}"))
    prepare(prepared_config)
    output = tmp_path / "prepared"
    persisted = pd.read_parquet(output / "references.parquet")
    assert {"target_masses", "backbone_id"}.isdisjoint(persisted)
    assert tuple(persisted.iloc[0][["sequence", "mods", "mod_sites"]]) == (sequence, mods, sites)
    expected = reference_residue_masses(sequence, mods, sites)
    restored = tmp_path / "roundtrip"
    restored.mkdir()
    MGFParser.process_single_file(output / "test/mouse/first.mgf", restored)
    library = SpecLibFlat()
    library.load_hdf(str(restored / "first.hdf"))
    precursor = library.precursor_df.iloc[0]
    np.testing.assert_array_equal(
        reference_residue_masses(precursor.sequence, precursor.mods, precursor.mod_sites), expected
    )


@pytest.mark.parametrize("residue", ["U", "O"])
def test_preparation_preserves_and_excludes_chemically_known_model_unsupported_residues(
    prepared_config, tmp_path, residue
):
    source = tmp_path / "second.mgf"
    source.write_text(source.read_text().replace("M[Oxidation]PEP", f"A{residue}A"))
    prepare(prepared_config)
    reference = pd.read_parquet(tmp_path / "prepared/references.parquet")
    assert reference.sequence.tolist() == ["PEPTIDE", "ACDE", f"A{residue}A"]
    settings = yaml.safe_load(prepared_config.read_text())
    settings["output_dir"] = "excluded"
    prepared_config.write_text(yaml.safe_dump(settings))
    (tmp_path / "exclude.txt").write_text(f"A{residue}A\n")
    summary = prepare(prepared_config)
    reference = pd.read_parquet(tmp_path / "excluded/references.parquet")
    assert reference.sequence.tolist() == ["PEPTIDE", "ACDE"]
    assert summary["selection"][0]["psms_excluded"] == 1


def _fragpipe_psms(rows):
    return pd.DataFrame(
        [
            {"Spectrum": f"{raw}.{scan}.{scan}.2", "Peptide": peptide, "Probability": value}
            for raw, scan, peptide, value in rows
        ]
    )


def _maxquant_evidence(rows):
    columns = ["Raw file", "MS/MS scan number", "Sequence", "PEP", "Reverse"]
    return pd.DataFrame(rows, columns=columns)


def _search_labels(prepared_config, table, engine):
    table.to_csv(prepared_config.parent / "search.tsv", sep="\t", index=False)
    config = yaml.safe_load(prepared_config.read_text())
    for entry in config["inputs"]:
        entry["label_search"] = {
            "path": "search.tsv",
            "engine": engine,
            "raw_file_column": "source_file",
            "scan_offset": 1,
            "probability_min": 0.99,
        }
    prepared_config.write_text(yaml.safe_dump(config))


@pytest.mark.parametrize(
    ("engine", "table", "sequences", "rejected"),
    [
        # The threshold is inclusive; ACDE falls below it.
        (
            "fragpipe",
            _fragpipe_psms(
                [("first.raw", 8, "PEPTIDE", 0.99), ("first.raw", 8, "ACDE", 0.989), ("second.raw", 8, "MPEP", 0.999)]
            ),
            ["PEPTIDE", "MPEP"],
            1,
        ),
        # ACDE is a decoy; the lower of the two MPEP evidence rows is below the threshold; a match without MS/MS is
        # ignored.
        (
            "maxquant",
            _maxquant_evidence(
                [
                    ("first.raw", 8, "PEPTIDE", 0.005, None),
                    ("first.raw", 8, "ACDE", 0.0, "+"),
                    ("second.raw", 8, "MPEP", 0.001, None),
                    ("second.raw", 8, "MPEP", 0.02, None),
                    ("second.raw", None, "MPEP", 0.0, None),
                ]
            ),
            ["PEPTIDE"],
            2,
        ),
    ],
)
def test_label_search_removes_decoy_and_low_probability_labels(
    prepared_config, tmp_path, engine, table, sequences, rejected
):
    _search_labels(prepared_config, table, engine)
    summary = prepare(prepared_config)
    reference = pd.read_parquet(tmp_path / "prepared/references.parquet")
    assert reference.sequence.tolist() == sequences
    assert reference.input_entry_id.tolist() == ["0"] * len(sequences)
    assert summary["selection"][0]["psms_label_rejected"] == rejected
    assert summary["selection"][0]["psms_deduplicated"] == 1


def test_label_search_requires_a_search_row_for_every_label(prepared_config, tmp_path):
    table = _fragpipe_psms([("first.raw", 8, "PEPTIDE", 0.999), ("first.raw", 8, "ACDE", 0.999)])
    _search_labels(prepared_config, table, "fragpipe")
    with pytest.raises(ValueError, match=r"1 reference labels have no search row.*'second\.raw'"):
        prepare(prepared_config)
    assert not (tmp_path / "prepared").exists()
