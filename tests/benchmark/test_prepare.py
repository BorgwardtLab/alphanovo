"""Prepared formats preserve entries, chemistry and shared cohort selection."""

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
from experiments.benchmark.prepare import app, prepare
from experiments.benchmark.scoring import score_predictions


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


def test_prepared_formats_preserve_two_labels_and_overlapping_native_ids(prepared_config, tmp_path):
    summary = prepare(prepared_config)
    assert summary == {"psms": 3, "spectra": 2}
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


def test_exclusions_are_applied_once_during_preparation(prepared_config, tmp_path):
    (tmp_path / "exclude.txt").write_text("PEPTLDE\n")
    result = CliRunner().invoke(app, [str(prepared_config)])
    assert result.exit_code == 0, result.exception
    reference = pd.read_parquet(tmp_path / "prepared/references.parquet")
    assert reference.sequence.tolist() == ["ACDE", "MPEP"]
    with pytest.raises(FileExistsError):
        prepare(prepared_config)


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
    assert prepare(prepared_config) == {"psms": 5, "spectra": 2}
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
        assert prepare(prepared_config) == {"psms": 3, "spectra": 2}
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
