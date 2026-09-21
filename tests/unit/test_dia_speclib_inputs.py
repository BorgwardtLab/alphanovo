"""Native AlphaBase regressions for peptide-faithful AlphaNovo library inputs."""

from pathlib import Path

import pandas as pd
from alphabase.protein.fasta import SpecLibFasta

from scripts.dia_search.peptide_inputs import alphanovo_peptide_sequences, prepare_tryptic_library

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
        for excision in (False, True):
            actual = _library(**settings)
            prepare_tryptic_library(actual, fasta, min_len=5, max_len=30, an_met_excision=excision)
            reference_rows = actual.precursor_df["protein_idxes"].map(
                lambda value: bool({"0", "1"}.intersection(value.split(";")))
            )
            pd.testing.assert_frame_equal(_precursors(actual.precursor_df.loc[reference_rows]), expected)


def test_an_internal_cleavage_sites_stay_intact_and_m_loss_is_single(tmp_path: Path) -> None:
    sequence = "MMACDKPEPTIRKAAAAK"
    fasta = _fasta(tmp_path, "an.fasta", [("a|alphanovo_1|alphanovo_1", sequence)])
    intact = _library()
    prepare_tryptic_library(intact, fasta, min_len=5, max_len=30)
    assert set(intact.precursor_df["sequence"]) == {sequence}
    assert set(intact.precursor_df["charge"]) == {2, 3}

    excised = _library()
    prepare_tryptic_library(excised, fasta, min_len=5, max_len=30, an_met_excision=True)
    assert set(excised.precursor_df["sequence"]) == {sequence, sequence[1:]}
    assert set(excised.precursor_df["protein_idxes"]) == {"0"}
    for candidate in (sequence, sequence[1:]):
        mods = excised.precursor_df.loc[excised.precursor_df["sequence"] == candidate, "mods"]
        assert mods.str.contains("Acetyl@Protein_N-term", regex=False).any()


def test_candidate_length_bounds_are_independent_for_single_m_loss() -> None:
    assert list(alphanovo_peptide_sequences("MPEPTID", min_len=7, max_len=8, an_met_excision=True)) == ["MPEPTID"]
    assert list(alphanovo_peptide_sequences("MMPEPTIDE", min_len=7, max_len=8, an_met_excision=True)) == ["MPEPTIDE"]
    assert list(alphanovo_peptide_sequences("MPEPTIDE", min_len=7, max_len=8)) == ["MPEPTIDE"]
    assert list(alphanovo_peptide_sequences("PEPTID", min_len=7, max_len=8, an_met_excision=True)) == []
    assert list(alphanovo_peptide_sequences("MMPEPTIDEKQ", min_len=7, max_len=8, an_met_excision=True)) == []


def test_shared_sources_merge_after_modification_expansion(tmp_path: Path) -> None:
    references = [
        ("sp|REF0|FIRST_HUMAN GN=FIRST", "AAAAAKPEPTIDEKGGGGGR"),
        ("sp|REF1|SECOND_HUMAN GN=SECOND", "LLLLLKPEPTIDEKTTTTTR"),
    ]
    # Indices 1 and 11 deliberately collide under suffix-based source matching.
    additions = [(f"a|alphanovo_{index}|alphanovo_{index}", "PEPTIDEK") for index in range(10)]
    fasta = _fasta(tmp_path, "shared.fasta", references + additions)
    library = _library(peptide_length_min=7)
    prepare_tryptic_library(library, fasta, min_len=7, max_len=30)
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


def test_native_metadata_and_case_sensitive_full_header_classification(tmp_path: Path) -> None:
    fasta = _fasta(
        tmp_path,
        "headers.fasta",
        [
            ("sp|NOVEL|ORDINARY alphanovo prediction GN=NOVELGENE PE=1", "PEPTIDEKAAAAAAAR"),
            ("sp|REFERENCE|ALPHANOVO uppercase is reference GN=REFGENE PE=1", "PEPTIDEKAAAAAAAR"),
        ],
    )
    library = _library()
    prepare_tryptic_library(library, fasta, min_len=5, max_len=30)
    library.append_protein_name()
    rows = library.precursor_df
    assert set(rows.loc[rows["proteins"] == "NOVEL", "sequence"]) == {"PEPTIDEKAAAAAAAR"}
    assert set(rows.loc[rows["proteins"] == "REFERENCE", "sequence"]) == {"PEPTIDEK", "AAAAAAAR"}
    proteins = library.protein_df.set_index("protein_id")
    assert proteins.loc["NOVEL", "full_name"] == "sp|NOVEL|ORDINARY"
    assert proteins.loc["NOVEL", "gene_org"] == "ORDINARY"
    assert proteins.loc["NOVEL", "gene_name"] == "NOVELGENE"
    assert proteins.loc["REFERENCE", "gene_name"] == "REFGENE"
    assert set(rows.loc[rows["proteins"] == "NOVEL", "genes"]) == {"NOVELGENE"}


def test_an_only_length_and_mz_exclusions_do_not_restore_candidates(tmp_path: Path) -> None:
    fasta = _fasta(tmp_path, "bounds.fasta", [("alphanovo_boundary", "MPEPTIDEK")])
    outside_length = _library()
    prepare_tryptic_library(outside_length, fasta, min_len=8, max_len=8)
    assert outside_length.precursor_df.empty

    rescued = _library()
    prepare_tryptic_library(rescued, fasta, min_len=8, max_len=8, an_met_excision=True)
    assert set(rescued.precursor_df["sequence"]) == {"PEPTIDEK"}

    outside_mz = _library(precursor_mz_min=10000.0, precursor_mz_max=11000.0)
    prepare_tryptic_library(outside_mz, fasta, min_len=7, max_len=8, an_met_excision=True)
    assert outside_mz.precursor_df.empty
