"""Native AlphaBase regressions for peptide-faithful AlphaNovo library inputs."""

from pathlib import Path

import pandas as pd
import pytest
from alphabase.protein.fasta import SpecLibFasta

from alphanovo.entrapment.panels import _write_augmented_fastas
from scripts.dia_search.peptide_inputs import (
    HLAInputs,
    LibraryForms,
    TrypticInputs,
    load_fasta_split,
    prepare_library,
)

PRECURSOR_KEYS = ["sequence", "mods", "mod_sites", "charge"]


def _fasta(tmp_path: Path, name: str, entries: list[tuple[str, str]]) -> Path:
    path = tmp_path / name
    path.write_text("".join(f">{header}\n{sequence}\n" for header, sequence in entries))
    return path


def _library(**overrides: object) -> SpecLibFasta:
    settings = {
        "max_missed_cleavages": 0,
        "peptide_length_min": 5,
        "peptide_length_max": 30,
        "precursor_charge_min": 2,
        "precursor_charge_max": 3,
        "precursor_mz_min": 50.0,
        "precursor_mz_max": 3000.0,
        "fix_mods": ["Carbamidomethyl@C"],
        "var_mods": ["Acetyl@Protein_N-term", "Oxidation@M"],
    }
    settings.update(overrides)
    return SpecLibFasta(**settings)


def _precursors(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[[*PRECURSOR_KEYS, "precursor_mz"]].sort_values(PRECURSOR_KEYS).reset_index(drop=True)


def test_canonical_precursors_equal_native_with_and_without_an(tmp_path: Path) -> None:
    references = [
        ("sp|REF1|FIRST_HUMAN GN=FIRST", "MPEPTICKACDMPEPTIDERQLIKPEPTIDEK"),
        ("sp|REF2|SECOND_HUMAN GN=SECOND", "MAMPEPTIDERACDEFGHIK"),
    ]
    reference_fasta = _fasta(tmp_path, "reference.fasta", references)
    mixed_fasta = _fasta(
        tmp_path,
        "mixed.fasta",
        [*references, ("a|alphanovo_1|alphanovo_1", "MMKAAARCCCCK")],
    )
    settings = {"I_to_L": True, "max_missed_cleavages": 1, "precursor_mz_min": 300.0}
    baseline = _library(**settings)
    baseline.import_and_process_fasta([str(reference_fasta)])
    expected = _precursors(baseline.precursor_df)
    assert "PEPTLCK" in set(expected["sequence"])
    assert expected["mods"].str.contains("Carbamidomethyl@C", regex=False).any()
    assert expected["mods"].str.contains("Acetyl@Protein_N-term", regex=False).any()
    assert set(expected["charge"]) == {2, 3}

    for fasta in (reference_fasta, mixed_fasta):
        actual = _library(**settings)
        prepare_library(actual, TrypticInputs(fasta), LibraryForms(min_len=5, max_len=30))
        reference_rows = actual.precursor_df["protein_idxes"].map(
            lambda value: bool({"0", "1"}.intersection(value.split(";")))
        )
        pd.testing.assert_frame_equal(_precursors(actual.precursor_df.loc[reference_rows]), expected)


def test_an_internal_cleavage_sites_and_leading_methionines_stay_intact(tmp_path: Path) -> None:
    sequence = "MMACDKPEPTIRKAAAAK"
    fasta = _fasta(tmp_path, "an.fasta", [("a|alphanovo_1|alphanovo_1", sequence)])
    intact = _library()
    prepare_library(intact, TrypticInputs(fasta), LibraryForms(min_len=5, max_len=30))
    assert set(intact.precursor_df["sequence"]) == {sequence}
    assert set(intact.precursor_df["charge"]) == {2, 3}

    assert set(intact.precursor_df["protein_idxes"]) == {"0"}
    assert intact.precursor_df["mods"].str.contains("Acetyl@Protein_N-term", regex=False).any()


def test_shared_sources_merge_after_modification_expansion(tmp_path: Path) -> None:
    references = [
        ("sp|REF0|FIRST_HUMAN GN=FIRST", "AAAAAKPEPTIDEKGGGGGR"),
        ("sp|REF1|SECOND_HUMAN GN=SECOND", "LLLLLKPEPTIDEKTTTTTR"),
    ]
    # Indices 1 and 11 deliberately collide under suffix-based source matching.
    additions = [(f"a|alphanovo_{index}|alphanovo_{index}", "PEPTIDEK") for index in range(10)]
    fasta = _fasta(tmp_path, "shared.fasta", references + additions)
    library = _library(peptide_length_min=7)
    prepare_library(library, TrypticInputs(fasta), LibraryForms(min_len=7, max_len=30))
    rows = library.precursor_df
    assert set(rows["sequence"]) == {"PEPTIDEK"}
    assert not rows.duplicated(PRECURSOR_KEYS).any()
    assert set(rows.loc[rows["mods"] == "", "protein_idxes"]) == {";".join(map(str, range(12)))}
    acetylated = rows.loc[rows["mods"] == "Acetyl@Protein_N-term"]
    assert set(acetylated["protein_idxes"]) == {";".join(map(str, range(2, 12)))}
    assert set(acetylated["charge"]) == {2, 3}
    assert set(acetylated["mod_sites"]) == {"0"}
    library.append_protein_name()
    unmodified = library.precursor_df.loc[library.precursor_df["mods"] == ""].iloc[0]
    assert set(unmodified["proteins"].split(";")) == {"REF0", "REF1"} | {f"alphanovo_{index}" for index in range(10)}


def test_appended_namespace_classifies_entries_and_keeps_metadata(tmp_path: Path) -> None:
    fasta = _fasta(
        tmp_path,
        "headers.fasta",
        [
            ("a|entrap_1|entrap_1", "PEPTIDEKAAAAAAAR"),
            ("sp|REFERENCE|alphanovo_in_reference GN=REFGENE PE=1", "PEPTIDEKAAAAAAAR"),
        ],
    )
    library = _library()
    prepare_library(library, TrypticInputs(fasta), LibraryForms(min_len=5, max_len=30))
    library.append_protein_name()
    rows = library.precursor_df
    assert set(rows.loc[rows["proteins"] == "entrap_1", "sequence"]) == {"PEPTIDEKAAAAAAAR"}
    assert set(rows.loc[rows["proteins"] == "REFERENCE", "sequence"]) == {"PEPTIDEK", "AAAAAAAR"}
    proteins = library.protein_df.set_index("protein_id")
    assert proteins.loc["REFERENCE", "gene_name"] == "REFGENE"


def test_entrapment_panel_fastas_round_trip_as_appended_entries(tmp_path: Path) -> None:
    proteome = _fasta(tmp_path, "proteome.fasta", [("sp|P1|REF_ECOLI", "MAAAAKPEPTIDEKGGGGGR")])
    _write_augmented_fastas(proteome, tmp_path, ["LLLLLKAAAAR"], ["EDITPEPKR"], {"LLLLLKAAAAR": {"sample"}})
    extended = tmp_path / "extended.fasta"

    reference, appended = load_fasta_split([str(extended)])
    assert [protein["sequence"] for protein in reference.values()] == ["MAAAAKPEPTIDEKGGGGGR"]
    assert [protein["sequence"] for protein in appended] == ["LLLLLKAAAAR", "EDITPEPKR"]
    library = _library()
    prepare_library(library, TrypticInputs(extended), LibraryForms(min_len=5, max_len=30))
    assert {"LLLLLKAAAAR", "EDITPEPKR"} <= set(library.precursor_df["sequence"])


def test_an_only_length_and_mz_exclusions_do_not_restore_candidates(tmp_path: Path) -> None:
    fasta = _fasta(tmp_path, "bounds.fasta", [("a|alphanovo_1|alphanovo_1", "MPEPTIDEK")])
    outside_length = _library()
    prepare_library(outside_length, TrypticInputs(fasta), LibraryForms(min_len=8, max_len=8))
    assert outside_length.precursor_df.empty

    outside_mz = _library(precursor_mz_min=10000.0, precursor_mz_max=11000.0)
    prepare_library(outside_mz, TrypticInputs(fasta), LibraryForms(min_len=7, max_len=9))
    assert outside_mz.precursor_df.empty


def test_appended_forms_replace_modification_rules_for_appended_entries_only(tmp_path: Path) -> None:
    references = [("sp|REF0|FIRST_HUMAN GN=FIRST", "MACDKPEPTMDEK")]
    appended = [("a|alphanovo_1|alphanovo_1", "MSCPEPTSK"), ("a|entrap_1|entrap_1", "SAMPLECK")]
    fasta = _fasta(tmp_path, "forms.fasta", references + appended)
    baseline = _library()
    prepare_library(
        baseline, TrypticInputs(_fasta(tmp_path, "reference.fasta", references)), LibraryForms(min_len=5, max_len=30)
    )
    forms = pd.DataFrame(
        {
            "sequence": ["MSCPEPTSK", "MSCPEPTSK", "SAMPLECK"],
            "mods": ["Carbamidomethyl@C", "Oxidation@M;Carbamidomethyl@C;Phospho@S", "Acetyl@Any_N-term"],
            "mod_sites": ["3", "1;3;8", "0"],
        }
    )
    library = _library()
    prepare_library(library, TrypticInputs(fasta), LibraryForms(min_len=5, max_len=30, appended=forms))
    rows = library.precursor_df
    reference_rows = rows["protein_idxes"] == "0"
    pd.testing.assert_frame_equal(_precursors(rows.loc[reference_rows]), _precursors(baseline.precursor_df))
    appended_rows = rows.loc[~reference_rows]
    observed = set(zip(appended_rows["sequence"], appended_rows["mods"], appended_rows["mod_sites"], strict=True))
    assert observed == set(zip(forms["sequence"], forms["mods"], forms["mod_sites"], strict=True))
    assert set(appended_rows["charge"]) == {2, 3}
    assert appended_rows["precursor_mz"].notna().all()


def test_appended_sequences_without_a_form_are_rejected(tmp_path: Path) -> None:
    fasta = _fasta(
        tmp_path, "missing.fasta", [("a|entrap_1|entrap_1", "SAMPLECK"), ("a|entrap_2|entrap_2", "PEPTIDEK")]
    )
    forms = pd.DataFrame({"sequence": ["PEPTIDEK"], "mods": [""], "mod_sites": [""]})
    library = _library()

    with pytest.raises(ValueError, match="SAMPLECK"):
        prepare_library(library, TrypticInputs(fasta), LibraryForms(min_len=5, max_len=30, appended=forms))


def test_reference_forms_enter_on_every_reference_protein_that_contains_them(tmp_path: Path) -> None:
    references = [
        ("sp|REF0|FIRST_HUMAN GN=FIRST", "SAMPLEKEFTPPVQAAYQKGGR"),
        ("sp|REF1|SECOND_HUMAN", "AAREFTPPVQAAYQKR"),
    ]
    fasta = _fasta(tmp_path, "reference_forms.fasta", [*references, ("a|alphanovo_1|alphanovo_1", "NEWPEPTIDEK")])
    forms = pd.DataFrame(
        {
            "sequence": ["EFTPPVQAAYQK", "EFTPPVQAAYQK", "FTPPVQAAYQK", "SAMPLEK", "SAMPLEKEF"],
            "mods": ["Glu->pyro-Glu@E^Any_N-term", "", "", "Acetyl@Any_N-term", ""],
            "mod_sites": ["1", "", "", "0", ""],
        }
    )
    library = _library()
    placed = prepare_library(library, TrypticInputs(fasta), LibraryForms(min_len=7, max_len=12, reference=forms))

    rows = library.precursor_df
    assert not rows.duplicated(PRECURSOR_KEYS).any()
    pyroglutamate = rows.loc[rows["mods"] == "Glu->pyro-Glu@E^Any_N-term"]
    assert set(pyroglutamate["protein_idxes"]) == {"0;1"}
    assert set(pyroglutamate["charge"]) == {2, 3}
    assert set(rows.loc[rows["sequence"] == "FTPPVQAAYQK", "protein_idxes"]) == {"0;1"}
    assert "Acetyl@Protein_N-term" in set(rows["mods"])
    assert "Acetyl@Any_N-term" not in set(rows["mods"])
    assert placed.to_dict("records") == [
        {"sequence": "EFTPPVQAAYQK", "mods": "Glu->pyro-Glu@E^Any_N-term", "mod_sites": "1", "in_digest": False},
        {"sequence": "EFTPPVQAAYQK", "mods": "", "mod_sites": "", "in_digest": True},
        {"sequence": "FTPPVQAAYQK", "mods": "", "mod_sites": "", "in_digest": False},
        {"sequence": "SAMPLEK", "mods": "Acetyl@Any_N-term", "mod_sites": "0", "in_digest": True},
        {"sequence": "SAMPLEKEF", "mods": "", "mod_sites": "", "in_digest": False},
    ]


def test_reference_forms_outside_the_reference_proteins_are_rejected(tmp_path: Path) -> None:
    fasta = _fasta(tmp_path, "reference.fasta", [("sp|REF0|FIRST_HUMAN", "SAMPLEKEFTPPVQAAYQKGGR")])
    forms = pd.DataFrame({"sequence": ["NEWPEPTIDEK"], "mods": [""], "mod_sites": [""]})

    with pytest.raises(ValueError, match="NEWPEPTIDEK"):
        prepare_library(_library(), TrypticInputs(fasta), LibraryForms(min_len=5, max_len=30, reference=forms))


@pytest.mark.parametrize("listed_appended_forms", [False, True])
def test_hla_library_adds_reference_forms_without_the_binding_filter(tmp_path: Path, listed_appended_forms) -> None:
    fasta = _fasta(
        tmp_path,
        "hla.fasta",
        [("sp|REF0|FIRST_HUMAN", "MKSAMPLEKEFTPPVQAAYQKGGR"), ("sp|REF1|SECOND_HUMAN", "AAQTPPVQAAYKFTPPVQAAYR")],
    )
    reference, _ = load_fasta_split([str(fasta)])
    reference_proteins = pd.DataFrame.from_dict(reference, orient="index").reset_index(drop=True)
    binders = pd.DataFrame({"sequence": ["SAMPLEKEF", "SAMPLEKEF"], "nAA": [9, 9]})
    appended = pd.DataFrame({"sequence": ["NEWPEPTMDEK"], "nAA": [11]})
    appended_forms = pd.DataFrame({"sequence": ["NEWPEPTMDEK"], "mods": ["Deamidated@N"], "mod_sites": ["1"]})
    forms = pd.DataFrame(
        {
            "sequence": ["FTPPVQAAY", "QTPPVQAAY", "SAMPLEKEF", "SAMPLEKEFTPPVQAAY"],
            "mods": ["", "Gln->pyro-Glu@Q^Any_N-term", "Oxidation@M", ""],
            "mod_sites": ["", "1", "3", ""],
        }
    )
    library = SpecLibFasta(fix_mods=[], precursor_charge_min=1, precursor_charge_max=2)

    placed = prepare_library(
        library,
        HLAInputs(binders, appended, reference_proteins),
        LibraryForms(
            min_len=8,
            max_len=14,
            appended=appended_forms if listed_appended_forms else None,
            reference=forms,
        ),
    )
    library.append_protein_name()

    rows = library.precursor_df
    assert not rows.duplicated(PRECURSOR_KEYS).any()
    assert set(rows["charge"]) == {1, 2}
    proteins = {
        (sequence, mods): names
        for sequence, mods, names in zip(rows["sequence"], rows["mods"], rows["proteins"], strict=True)
    }
    appended_rows = (
        {("NEWPEPTMDEK", "Deamidated@N"): "1"}
        if listed_appended_forms
        else {("NEWPEPTMDEK", ""): "1", ("NEWPEPTMDEK", "Oxidation@M"): "1"}
    )
    assert proteins == {
        ("SAMPLEKEF", ""): "0",
        ("SAMPLEKEF", "Oxidation@M"): "0;REF0",
        ("FTPPVQAAY", ""): "REF0;REF1",
        ("QTPPVQAAY", "Gln->pyro-Glu@Q^Any_N-term"): "REF1",
        **appended_rows,
    }
    assert placed.to_dict("records") == [
        {"sequence": "FTPPVQAAY", "mods": "", "mod_sites": "", "in_digest": False},
        {"sequence": "QTPPVQAAY", "mods": "Gln->pyro-Glu@Q^Any_N-term", "mod_sites": "1", "in_digest": False},
        {"sequence": "SAMPLEKEF", "mods": "Oxidation@M", "mod_sites": "3", "in_digest": True},
    ]
