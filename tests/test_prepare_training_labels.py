"""Explicit supervised eligibility preserves source annotations and measurements."""

import pandas as pd
import pytest
from alphabase.spectral_library.flat import SpecLibFlat
from typer.testing import CliRunner

from alphanovo.tokenizers import Alphabet
from scripts.preprocessing import prepare_training_labels as preparation


@pytest.fixture
def labeled_library(tmp_path):
    library = SpecLibFlat()
    library._precursor_df = pd.DataFrame(
        {
            "source_file": ["input.mgf"] * 4,
            "spec_idx": [10, 11, 12, 13],
            "sequence": ["PEPTIDE", "CHEGGQSYK", "MPEP", "MPEP"],
            "mods": ["", "Carbamidomethyl@C;Ammonia-loss@C^Any_N-term", "MassShift:+1.125@M", "Oxidation@M"],
            "mod_sites": ["", "1;1", "1", "1"],
            "nAA": [7, 9, 4, 4],
            "precursor_mz": [500.0, 524.71069, 320.0, 330.0],
            "charge": [2, 2, 3, 3],
            "rt": [10.0, 20.0, 30.0, 40.0],
            "isolation_window_target_mz": [500.0, 525.0, 320.0, 330.0],
            "isolation_window_lower_offset": [0.5] * 4,
            "isolation_window_upper_offset": [0.6] * 4,
            "flat_frag_start_idx": [0, 2, 4, 6],
            "flat_frag_stop_idx": [2, 4, 6, 8],
        }
    )
    library._fragment_df = pd.DataFrame(
        {"mz": [100.0 + i for i in range(8)], "intensity": [10.0 + i for i in range(8)]}
    )
    library._protein_df = pd.DataFrame()
    source = tmp_path / "references.hdf"
    library.save_hdf(str(source))
    library.load_hdf(str(source))
    return library, source, tmp_path / "training.hdf"


@pytest.mark.parametrize("custom_alphabet", [False, True], ids=["standard", "unmodified"])
def test_training_selection_preserves_retained_spectra(labeled_library, custom_alphabet, caplog):
    library, source, output = labeled_library
    alphabet = Alphabet(modifications={}, smiles_equivalences={}) if custom_alphabet else None
    expected_indices = [0] if custom_alphabet else [0, 3]
    counts = preparation.prepare_training_labels(source, output, alphabet=alphabet)
    assert counts == {
        "input_spectra": 4,
        "retained_spectra": len(expected_indices),
        "excluded_spectra": 4 - len(expected_indices),
    }

    prepared = SpecLibFlat()
    prepared.load_hdf(str(output))
    expected = library.precursor_df.iloc[expected_indices].copy().reset_index(drop=True)
    expected["flat_frag_start_idx"] = list(range(0, 2 * len(expected_indices), 2))
    expected["flat_frag_stop_idx"] = list(range(2, 2 * len(expected_indices) + 1, 2))
    pd.testing.assert_frame_equal(prepared.precursor_df, expected)
    fragment_indices = [index * 2 + offset for index in expected_indices for offset in (0, 1)]
    pd.testing.assert_frame_equal(
        prepared.fragment_df, library.fragment_df.iloc[fragment_indices].reset_index(drop=True)
    )

    restored_source = SpecLibFlat()
    restored_source.load_hdf(str(source))
    pd.testing.assert_frame_equal(restored_source.precursor_df, library.precursor_df)
    pd.testing.assert_frame_equal(restored_source.fragment_df, library.fragment_df)
    exclusions = pd.read_csv(output.with_suffix(".excluded.csv"), keep_default_na=False)
    assert exclusions["spec_idx"].tolist() == ([11, 12, 13] if custom_alphabet else [11, 12])
    assert exclusions["source_file"].eq("input.mgf").all()
    assert "Multiple residue annotations at site 1" in exclusions.iloc[0]["reason"]
    assert "explicit source definitions" in exclusions.iloc[1]["reason"]
    assert f"retained {len(expected_indices)}/4 spectra" in caplog.text


@pytest.mark.parametrize(
    ("sequence", "mods", "sites"),
    [("", "", ""), ("MPEP", "MissingModification@M", "1"), ("MPEP", "Oxidation@M", "2")],
    ids=["missing-label", "unknown-modification", "invalid-site"],
)
def test_invalid_annotations_fail_before_writing(labeled_library, sequence, mods, sites):
    library, source, output = labeled_library
    library._precursor_df.loc[3, ["sequence", "mods", "mod_sites"]] = [sequence, mods, sites]
    library.save_hdf(str(source))
    with pytest.raises(ValueError, match=r"Invalid required label.*spectrum 13"):
        preparation.prepare_training_labels(source, output)
    assert not output.exists()
    assert not output.with_suffix(".excluded.csv").exists()


def test_empty_training_selection_fails(labeled_library):
    library, source, output = labeled_library
    library._precursor_df = library.precursor_df.iloc[[1, 2]].copy()
    library.save_hdf(str(source))
    with pytest.raises(ValueError, match=r"No model-encodable targets.*excluded 2 spectra"):
        preparation.prepare_training_labels(source, output)
    assert not output.exists()


@pytest.mark.parametrize("replace_source", [True, False], ids=["source", "existing-output"])
def test_training_preparation_requires_fresh_output(labeled_library, replace_source):
    _library, source, output = labeled_library
    output = source if replace_source else output
    if not replace_source:
        output.write_bytes(b"existing output")
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        preparation.prepare_training_labels(source, output)
    assert output.read_bytes() == before


def test_training_preparation_cli(labeled_library, monkeypatch):
    _library, source, output = labeled_library
    monkeypatch.setattr(preparation, "configure_logging", lambda *_args: None)
    result = CliRunner().invoke(preparation.app, [str(source), str(output)])
    assert result.exit_code == 0, result.output
    prepared = SpecLibFlat()
    prepared.load_hdf(str(output))
    assert prepared.precursor_df["spec_idx"].tolist() == [10, 13]
    assert output.with_suffix(".excluded.csv").is_file()


def test_numeric_training_targets_require_declared_source_mapping(labeled_library, tmp_path):
    library, source, output = labeled_library
    library._precursor_df.loc[2, "mods"] = "MassShift:+15.995@M"
    library._precursor_df["source_spectrum_id"] = ["0007", "middle", "opaque=x,y", "42"]
    library.save_hdf(str(source))
    definitions = tmp_path / "producer.json"
    definitions.write_text('{"MassShift:+15.995@M": "Oxidation@M"}')
    result = preparation.prepare_training_labels(source, output, source_definitions=definitions)
    assert result["retained_spectra"] == 3
    restored = SpecLibFlat()
    restored.load_hdf(str(output))
    assert restored.precursor_df["source_spectrum_id"].tolist() == ["0007", "opaque=x,y", "42"]
    assert restored.precursor_df["mods"].tolist() == ["", "Oxidation@M", "Oxidation@M"]
    original = SpecLibFlat()
    original.load_hdf(str(source))
    assert original.precursor_df.loc[2, "mods"] == "MassShift:+15.995@M"
